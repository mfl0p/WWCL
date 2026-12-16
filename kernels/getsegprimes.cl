/*
	Copyright (C) 2026 Bryan Little

	This file is part of WWCL.

	WWCL is free software: you can redistribute it and/or modify
	it under the terms of the GNU General Public License as published by
	the Free Software Foundation, either version 3 of the License, or
	(at your option) any later version.

	WWCL is distributed in the hope that it will be useful,
	but WITHOUT ANY WARRANTY; without even the implied warranty of
	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
	GNU General Public License for more details.

	You should have received a copy of the GNU General Public License
	along with WWCL.  If not, see <https://www.gnu.org/licenses/>.
*/

/*
	getsegprimes.cl
	Bryan Little, Dec 2026

	Segmented sieve of Eratosthenes with sieve primes up to 2^32 (or sqrt(pmax) when that is smaller).
	Creates a segment of candidate offsets to pass to the Wieferich kernel.

	Only odd numbers are represented.  Bit j of a segment is the odd number low + 2j.
	A segment is split into blocks of BITMAP_BITS odd numbers, one work-group per block.

	The odd primes are split three ways:
	  presieve  the 16 odd primes 3..59, literals from PRESIEVE_LIST, no table
	  medium    sieve primes 61 <= p < 524288 (the first nmed table entries), crossed off in local memory
	  large     the rest of the table, up to 2^32, crossed off in a global bit array
	The split was chosen with a benchmark of presieve counts and medium limits (RTX 5090, Dec 2026).

	The sieve prime table g_sp is in global memory, one uint p per prime, starting at 61 (4 bytes per
	prime, about 0.8GB for the primes to 2^32).  Neighbouring work-items read neighbouring entries,
	so the reads coalesce.  The segment start mod p is found with two 64-bit modulos (mod96_horner).

	Two kernels run per segment:

	1) sievelarge, one work-item per sieve prime.
	   Finds the first bit j of an odd multiple of p in the segment.
	   Medium primes store j in g_j0 for getsegprimes.  Large primes hit a block at most once (their odd
	   multiples are 2p > 2^20 apart, a block spans 2^18), so they set their bits here with global atomic_or into g_bits (one bit per odd number of the
	   segment, range/16 bytes).

	2) getsegprimes, one work-group of SIEVE_LS work-items per block, a local memory bit array of
	   BITMAP_WORDS uints:
	   a) load the block's words of g_bits (coalesced) and clear them for the next segment
	   b) presieve the odd primes 3..59, expanded from #defines with literal primes so the compiler
	      turns the modulos into multiplies.  No atomics: each work-item owns its words.
	   c) cross off the medium primes with local atomic_or, starting from g_j0
	   d) count the survivors per work-item, one local atomic per work-item and one global atomic
	      per work-group reserve the output slots, then each work-item writes its offsets

	Below 2^64 a sieve prime starts crossing off at p^2, so the sieve primes themselves are kept,
	and the presieve primes 3..59 are unmarked in a block that contains them.
*/

#ifndef BITMAP_WORDS
#define BITMAP_WORDS 4096
#endif

// static inline, or an ordinary function under OpenCL C 1.1 (common.cl, built before this file)
#ifndef STATIC_INLINE
#define STATIC_INLINE static inline
#endif
#define BITMAP_BITS (BITMAP_WORDS * 32)
#define BITMAP_RANGE (BITMAP_BITS * 2)
#define SIEVE_LS 256

// presieve list: X(index, odd prime Q, bits 0, Q, 2Q, ... < 32), the 16 odd primes 3..59.
// Q is a literal in every expansion, so the compiler turns each % Q into a multiply.
// The table's sieve primes start at 61.
#define NPRESIEVE 16
#define PRESIEVE_LIST(X) \
	X( 0,   3u, 0x49249249u) X( 1,   5u, 0x42108421u) X( 2,   7u, 0x10204081u) X( 3,  11u, 0x00400801u) \
	X( 4,  13u, 0x04002001u) X( 5,  17u, 0x00020001u) X( 6,  19u, 0x00080001u) X( 7,  23u, 0x00800001u) \
	X( 8,  29u, 0x20000001u) X( 9,  31u, 0x80000001u) X(10,  37u, 0x00000001u) X(11,  41u, 0x00000001u) \
	X(12,  43u, 0x00000001u) X(13,  47u, 0x00000001u) X(14,  53u, 0x00000001u) X(15,  59u, 0x00000001u)
#define PRESIEVE_MAX 59

// 2^64 mod Q for a literal Q, folded by the compiler
#define M64(Q) ((uint)((0xFFFFFFFFFFFFFFFFUL % (Q) + 1UL) % (Q)))

// first block bit of presieve prime I, one work-item per prime (NPRESIEVE <= SIEVE_LS)
#define PRE_SJ(I, Q, PAT) \
	if(lid == I) sj[I] = block_bit( first_bit(mod96_u32(low, Q, M64(Q)), Q), jb % Q, Q );

// presieve prime I into word mask m: b = first bit of word w on a multiple of Q
#define PRE_MARK(I, Q, PAT) { \
		uint b = sj[I] + Q - (w32 % Q); \
		if(b >= Q) b -= Q; \
		m |= (b < 32) ? ((PAT) << b) : 0; }

// keep presieve prime Q when it is in the word starting at odd number wlo
#define PRE_KEEP(I, Q, PAT) \
	if((ulong)Q >= wlo && (ulong)Q - wlo < 64) m &= ~(1u << ((uint)((ulong)Q - wlo) >> 1));

// bit counts.  The host builds this file with the newest -cl-std the device supports.
// popcount() is built in from OpenCL C 1.2, ctz() from OpenCL C 2.0 (and 3.0).  Older versions
// use the bit-trick versions below.  clz() is built in from OpenCL C 1.0.
#if !defined(__OPENCL_C_VERSION__) || __OPENCL_C_VERSION__ < 120
// OpenCL C 1.1
STATIC_INLINE uint sieve_popc(uint x){
	x = x - ((x >> 1) & 0x55555555u);
	x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
	x = (x + (x >> 4)) & 0x0F0F0F0Fu;
	return (x * 0x01010101u) >> 24;
}
#else
#define sieve_popc(_X) popcount(_X)
#endif
#if defined(__OPENCL_C_VERSION__) && __OPENCL_C_VERSION__ >= 200
#define sieve_ctz(_X) ctz(_X)
#else
// OpenCL C 1.1 and 1.2: count trailing zeros of a nonzero uint from clz
#define sieve_ctz(_X) (31u - clz((_X) & (0u - (_X))))
#endif

// x mod p for a 96-bit x and 32-bit odd p, m = 2^64 mod p.  One 64-bit modulo.
STATIC_INLINE uint mod96_u32(const cl_uint96_t x, const uint p, const uint m){
	const ulong lo = ((ulong)x.mid << 32) | (ulong)x.lo;
	const ulong t = (ulong)x.hi * m;	// <= (2^32-1)^2 = 2^64 - 2^33 + 1
	ulong s = t + lo;
	// carry: 2^64 == m (mod p).  s < t here, so s + m does not overflow.
	if(s < t) s += m;
	return (uint)(s % p);
}

// x mod p for a 96-bit x and 32-bit p, no precomputed constant: two 64-bit modulos (Horner, 32 bits at a time)
STATIC_INLINE uint mod96_horner(const cl_uint96_t x, const uint p){
	ulong s = (((ulong)x.hi << 32) | (ulong)x.mid) % p;
	s = (s << 32) | (ulong)x.lo;
	return (uint)(s % p);
}

// first j >= 0 with x + 2j == 0 (mod p), given r = x mod p, p odd.  Result < p.
STATIC_INLINE uint first_bit(const uint r, const uint p){
	const uint t = (r == 0) ? 0 : p - r;
	return (t & 1) ? (t >> 1) + (p >> 1) + 1 : (t >> 1);	// (t + p)/2 without overflow
}

// segment bit j0 of a multiple of p moved to the block starting at segment bit jb, r = jb mod p
STATIC_INLINE uint block_bit(const uint j0, const uint r, const uint p){
	return (j0 >= r) ? j0 - r : j0 + p - r;
}


__kernel void sievelarge(const cl_uint96_t low, const uint nbits, const uint nsieve, const uint nmed,
			__global const uint *g_sp, __global uint *g_j0, __global uint *g_bits)
{
	const uint gid = get_global_id(0);
	if(gid >= nsieve) return;

	const uint p = g_sp[gid];
	ulong j = first_bit( mod96_horner(low, p), p );

	if(gid < nmed){
		g_j0[gid] = (uint)j;
		return;
	}

	// below 2^64: don't cross off p itself, start at p^2 if it is in or past the segment start
	if(!low.hi){
		const ulong lo64 = ((ulong)low.mid << 32) | (ulong)low.lo;
		const ulong pp = (ulong)p * p;
		if(pp > lo64){
			const ulong js = (pp - lo64) >> 1;
			if(js > j) j = js;
		}
	}

	for(; j < nbits; j += p){
		atomic_or(&g_bits[(uint)(j >> 5)], 1u << ((uint)j & 31));
	}
}


__kernel __attribute__ ((reqd_work_group_size(SIEVE_LS, 1, 1)))
void getsegprimes(const cl_uint96_t low, const uint max_offset, const uint nmed, const uint psize,
			__global const uint *g_sp, __global const uint *g_j0, __global uint *g_bits,
			__global uint *g_primecount, __global uint *g_offset)
{
	__local uint bitmap[BITMAP_WORDS];
	__local uint sj[NPRESIEVE];
	__local uint lcount;
	__local uint gbase;

	const uint lid = get_local_id(0);
	const uint group = get_group_id(0);
	const uint jb = group * BITMAP_BITS;		// segment bit of block bit 0
	const uint group_offset = jb << 1;		// = group * BITMAP_RANGE, offset of block bit 0

	// block bits with offset < max_offset, 0 for a block past the end of the range
	uint nbits = 0;
	if(max_offset > group_offset){
		const uint n = (max_offset - group_offset + 1) >> 1;
		nbits = (n < BITMAP_BITS) ? n : BITMAP_BITS;
	}

	// the p^2 rule and keeping the presieve primes only matter below 2^64
	const ulong lo64 = ((ulong)low.mid << 32) | (ulong)low.lo;
	const ulong blo = lo64 + (ulong)group_offset;		// odd number of block bit 0
	const int below64 = (low.hi == 0) && (blo >= lo64);

	// first block bit of each presieve prime
	PRESIEVE_LIST(PRE_SJ)
	if(lid == 0) lcount = 0;
	barrier(CLK_LOCAL_MEM_FENCE);

	// a) + b) load and clear the large prime bits, presieve, mask bits past max_offset.
	// Every word is cleared, also in a block past the end, sievelarge marked them all.
	__global uint *gw = g_bits + group * BITMAP_WORDS;
	for(uint w = lid; w < BITMAP_WORDS; w += SIEVE_LS){
		const uint w32 = w * 32;
		uint m = gw[w];
		gw[w] = 0;
		if(w32 < nbits){
			PRESIEVE_LIST(PRE_MARK)
			// only a block starting at or below 59 holds a presieve prime (blo is small, wlo can't wrap)
			if(below64 && blo <= PRESIEVE_MAX){
				const ulong wlo = blo + 64 * (ulong)w;
				if(wlo <= PRESIEVE_MAX){
					PRESIEVE_LIST(PRE_KEEP)
				}
			}
			if(nbits - w32 < 32) m |= 0xFFFFFFFFu << (nbits - w32);
		}
		else{
			m = 0xFFFFFFFFu;
		}
		bitmap[w] = m;
	}
	barrier(CLK_LOCAL_MEM_FENCE);

	// uniform: nothing to sieve or write in a block past the end of the range
	if(!nbits) return;

	// c) medium primes, local memory atomics
	for(uint i = lid; i < nmed; i += SIEVE_LS){
		const uint p = g_sp[i];
		uint j = block_bit(g_j0[i], jb % p, p);
		if(below64){
			const ulong pp = (ulong)p * p;
			if(pp > blo){
				const ulong js = (pp - blo) >> 1;
				if(js >= nbits) continue;
				if(js > j) j = (uint)js;
			}
		}
		for(; j < nbits; j += p){
			atomic_or(&bitmap[j >> 5], 1u << (j & 31));
		}
	}
	barrier(CLK_LOCAL_MEM_FENCE);

	// d) compact and write the candidate offsets
	uint cnt = 0;
	for(uint w = lid; w < BITMAP_WORDS; w += SIEVE_LS){
		cnt += sieve_popc(~bitmap[w]);
	}
	const uint off = cnt ? atomic_add(&lcount, cnt) : 0;
	barrier(CLK_LOCAL_MEM_FENCE);

	if(lid == 0){
		gbase = lcount ? atomic_add(&g_primecount[0], lcount) : 0;
	}
	barrier(CLK_LOCAL_MEM_FENCE);

	uint idx = gbase + off;
	for(uint w = lid; w < BITMAP_WORDS; w += SIEVE_LS){
		uint m = ~bitmap[w];
		while(m){
			const uint b = sieve_ctz(m);
			m &= m - 1;
			// never write past the offset array, the count still grows so the host reports the overflow
			if(idx < psize) g_offset[idx] = group_offset + ((w * 32 + b) << 1);
			++idx;
		}
	}
}
