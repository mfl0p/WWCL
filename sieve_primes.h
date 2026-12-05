/*
	sieve_primes.h - host side helpers for the sieve of Eratosthenes kernels (kernels/getsegprimes.cl)

	The kernels need the primes 127 <= p <= min(2^32 - 1, sqrt(pmax - 1)) as a table of
	uint p in global memory (the host adds 61..113 before them, 3..59 are presieved by getsegprimes).
	They are generated on the CPU with an odd-only segmented sieve and handed to a callback in
	chunks, so the host never holds the whole table (about 203 million primes, 0.8GB, for 2^32).
*/
#pragma once
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <thread>

// first generated table prime.  The odd primes below it: 3..59 are presieved by getsegprimes, 61..113
// are the first table entries (g_table_small)
#define SIEVE_FIRST_PRIME 127

// largest table prime is below 2^32
#define SIEVE_MAX_LIMIT 0xFFFFFFFFu

// floor(sqrt(n)) for any 128-bit n, clamped to 2^32-1
static inline uint32_t sieve_isqrt(__uint128_t n){
	if(n >> 64) return SIEVE_MAX_LIMIT;
	const uint64_t x = (uint64_t)n;
	uint64_t r = (uint64_t)sqrt((double)x);
	if(r > 0xFFFFFFFFull) r = 0xFFFFFFFFull;
	while(r * r > x) --r;
	while(r < 0xFFFFFFFFull && (r + 1) * (r + 1) <= x) ++r;
	return (uint32_t)r;
}

// upper bound of the number of table primes <= x (Dusart 2010: pi(x) <= x/ln x (1 + 1/ln x + 2.51/ln^2 x), x >= 355991)
static inline uint64_t sieve_count_bound(uint32_t x){
	if(x < 355991) return (x < 1000) ? 200 : (uint64_t)(1.3 * x / log((double)x)) + 64;
	const double l = log((double)x);
	return (uint64_t)((double)x / l * (1.0 + 1.0 / l + 2.51 / (l * l))) + 64;
}

/*
	Generates the table primes SIEVE_FIRST_PRIME <= p <= maxp, ascending, and calls
	flush(const uint32_t *chunk, size_t count) for every chunk of at most chunk_len entries.
	Also records in seg_hi / seg_count, for each sieve segment, the largest number it covered and the
	number of table primes up to it, so the host can find a count >= pi(x) without the table.
	Segments are sieved by up to nthreads threads, one segment each per round, and flushed in order.
	Returns the number of table primes.
*/
template<class F>
static inline uint64_t sieve_make_primes(uint32_t maxp, size_t chunk_len, F flush,
					std::vector<uint32_t> &seg_hi, std::vector<uint32_t> &seg_count, unsigned nthreads = 0){
	seg_hi.clear();
	seg_count.clear();
	if(maxp < SIEVE_FIRST_PRIME) return 0;

	if(nthreads == 0){
		nthreads = std::thread::hardware_concurrency();
		if(nthreads > 8) nthreads = 8;
	}
	if(nthreads < 1) nthreads = 1;

	// base primes up to sqrt(maxp) <= 65535
	const uint32_t root = sieve_isqrt(maxp);
	std::vector<uint32_t> base;
	{
		std::vector<uint8_t> comp(root + 1, 0);
		for(uint32_t i = 3; i <= root; i += 2){
			if(comp[i]) continue;
			base.push_back(i);
			for(uint64_t j = (uint64_t)i * i; j <= root; j += 2 * i) comp[j] = 1;
		}
	}

	// the base primes 3..13 are copied from a pattern of odd numbers with period 3*5*7*11*13 = 15015,
	// pattern index k is the odd number SIEVE_FIRST_PRIME + 2k modulo the period
	const uint32_t PER = 15015;
	const size_t npat = (root >= 13) ? 5 : 0;	// base[0..4] = 3, 5, 7, 11, 13
	std::vector<uint8_t> pat;
	if(npat){
		pat.assign(2 * PER, 0);		// twice the period, so a copy can start anywhere
		for(uint32_t k = 0; k < 2 * PER; ++k){
			const uint64_t n = SIEVE_FIRST_PRIME + 2 * (uint64_t)k;
			pat[k] = (n % 3 == 0 || n % 5 == 0 || n % 7 == 0 || n % 11 == 0 || n % 13 == 0);
		}
	}

	// odd-only segments: index k of segment s is the number SIEVE_FIRST_PRIME + 2*(s*SEG + k)
	const uint32_t SEG = 1u << 18;
	const uint64_t nseg = ((uint64_t)maxp - SIEVE_FIRST_PRIME) / (2 * (uint64_t)SEG) + 1;

	std::vector<std::vector<uint8_t>> comp(nthreads, std::vector<uint8_t>(SEG));
	std::vector<std::vector<uint32_t>> out(nthreads);

	auto sieve_segment = [&](unsigned t, uint64_t sidx){
		uint8_t *c = comp[t].data();
		std::vector<uint32_t> &o = out[t];
		o.clear();
		const uint64_t lo = SIEVE_FIRST_PRIME + 2 * sidx * SEG;
		const uint64_t hi = lo + 2 * (uint64_t)SEG;		// exclusive
		if(npat){
			uint32_t pos = (uint32_t)((sidx * SEG) % PER);
			for(uint32_t k = 0; k < SEG; ){
				const uint32_t len = (SEG - k < PER) ? SEG - k : PER;
				memcpy(c + k, pat.data() + pos, len);
				k += len;
			}
		}
		else{
			memset(c, 0, SEG);
		}
		for(size_t i = npat; i < base.size(); ++i){
			const uint64_t p = base[i];
			const uint64_t pp = p * p;
			if(pp >= hi) break;
			uint64_t st = (pp > lo) ? pp : ((lo + p - 1) / p) * p;
			if((st & 1) == 0) st += p;
			for(uint64_t j = (st - lo) >> 1; j < SEG; j += p) c[j] = 1;
		}
		for(uint32_t k = 0; k < SEG; ++k){
			// skip 8 composites at a time
			if((k & 7) == 0 && k + 8 <= SEG){
				uint64_t w;
				memcpy(&w, c + k, 8);
				if(w == 0x0101010101010101ull){ k += 7; continue; }
			}
			const uint64_t n = lo + 2 * (uint64_t)k;
			if(n > maxp) break;
			if(!c[k]){
				o.push_back((uint32_t)n);
			}
		}
	};

	std::vector<uint32_t> chunk;
	chunk.reserve(chunk_len);
	uint64_t total = 0;

	for(uint64_t s0 = 0; s0 < nseg; s0 += nthreads){
		const unsigned nt = (nseg - s0 < nthreads) ? (unsigned)(nseg - s0) : nthreads;
		if(nt == 1){
			sieve_segment(0, s0);
		}
		else{
			std::vector<std::thread> th;
			for(unsigned t = 0; t < nt; ++t) th.emplace_back(sieve_segment, t, s0 + t);
			for(auto &x : th) x.join();
		}
		// flush in order
		for(unsigned t = 0; t < nt; ++t){
			const uint64_t lo = SIEVE_FIRST_PRIME + 2 * (s0 + t) * SEG;
			const uint64_t last = (lo + 2 * (uint64_t)SEG - 2 > maxp) ? maxp : lo + 2 * (uint64_t)SEG - 2;
			for(const uint32_t e : out[t]){
				chunk.push_back(e);
				if(chunk.size() == chunk_len){
					flush(chunk.data(), chunk.size());
					chunk.clear();
				}
			}
			total += out[t].size();
			seg_hi.push_back((uint32_t)last);
			seg_count.push_back((uint32_t)total);
		}
	}
	if(!chunk.empty()) flush(chunk.data(), chunk.size());
	return total;
}

// a count >= the number of table primes <= x, at most one sieve segment too many
static inline uint32_t sieve_count_le(const std::vector<uint32_t> &seg_hi, const std::vector<uint32_t> &seg_count, uint32_t x){
	if(seg_hi.empty() || x < SIEVE_FIRST_PRIME) return 0;
	size_t a = 0, b = seg_hi.size() - 1;
	while(a < b){
		const size_t mid = (a + b) >> 1;
		if(seg_hi[mid] >= x) b = mid; else a = mid + 1;
	}
	return seg_count[a];
}
