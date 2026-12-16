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
	sieve_primes.h - host side helpers for the sieve of Eratosthenes kernels (kernels/getsegprimes.cl)

	The kernels need the primes 127 <= p <= min(2^32 - 1, sqrt(pmax - 1)) as a table of
	uint p in global memory (the host adds 61..113 before them, 3..59 are presieved by getsegprimes).
	They are generated on the CPU by primesieve (https://github.com/kimwalisch/primesieve), one
	primesieve::iterator on 1 thread, and handed to a callback in chunks, so the host never holds the
	whole table (about 203 million primes, 0.8GB, for 2^32).
*/
#pragma once
#include <stdint.h>
#include <math.h>
#include <vector>
#include <chrono>
#include <primesieve.hpp>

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
	The full table, all the table primes below 2^32 (maxp = SIEVE_MAX_LIMIT): the number of primes, their
	sum, their index-weighted sum (the sum of (i+1)*p_i for the i-th prime from 0, mod 2^64, which a wrong
	order changes) and the last prime.  Values from two generators (primesieve and a segmented sieve of
	Eratosthenes); the count is pi(2^32) = 203280221 less the 30 primes below 127, and the sum is the sum of
	the primes below 2^32, 425649736193687430, less 2 + 3 + ... + 113 = 1593.
*/
#define SIEVE_FULL_COUNT 203280191ull
#define SIEVE_FULL_SUM 425649736193685837ull
#define SIEVE_FULL_WSUM 3616010255706119196ull
#define SIEVE_FULL_LAST 4294967291u

// what sieve_make_primes generated, and its check
struct sieve_stats {
	double gen_sec;		// generation time, without the flushes and the check
	uint64_t count;		// primes flushed
	uint64_t sum;		// their sum, mod 2^64
	uint64_t wsum;		// sum of (i+1)*p_i, mod 2^64
	uint32_t last;		// the last prime
	bool full;		// maxp = SIEVE_MAX_LIMIT: the values above were compared with the SIEVE_FULL_ ones
	bool ok;		// ascending, the count agrees with the block counts, and (full) the SIEVE_FULL_ values
};

/*
	Generates the table primes SIEVE_FIRST_PRIME <= p <= maxp, ascending, and calls
	flush(const uint32_t *chunk, size_t count) for every chunk of at most chunk_len entries.
	Also records in seg_hi / seg_count, for each block of SIEVE_BLOCK numbers from SIEVE_FIRST_PRIME, the
	largest odd number it covers and the number of table primes up to it, so the host can find a count
	>= pi(x) without the table.  primesieve runs on 1 thread: a primesieve::iterator, its primes read
	in bulk (generate_next_primes).
	Every chunk is checked just before it is flushed: the primes must ascend, and their count, sum and
	index-weighted sum are kept.  With maxp = SIEVE_MAX_LIMIT they must be the known values of the full
	table, so an error in the generation is found.  stats, if given, gets the values, the result of the
	check and the generation time (without the checks and flushes).
	Returns the number of table primes.
*/
#define SIEVE_BLOCK (1u << 19)

template<class F>
static inline uint64_t sieve_make_primes(uint32_t maxp, size_t chunk_len, F flush,
					std::vector<uint32_t> &seg_hi, std::vector<uint32_t> &seg_count, sieve_stats *stats = NULL){
	const auto t0 = std::chrono::steady_clock::now();
	double flush_sec = 0;
	seg_hi.clear();
	seg_count.clear();
	sieve_stats st = {};
	st.full = (maxp == SIEVE_MAX_LIMIT);
	bool ascending = true;
	if(maxp < SIEVE_FIRST_PRIME){
		st.ok = !st.full;
		if(stats) *stats = st;
		return 0;
	}

	primesieve::set_num_threads(1);
	primesieve::iterator it(SIEVE_FIRST_PRIME, maxp);

	std::vector<uint32_t> chunk;
	chunk.reserve(chunk_len);
	auto flush_chunk = [&](){
		const auto f0 = std::chrono::steady_clock::now();
		// the check, on the values flushed
		uint64_t n = st.count, sum = st.sum, wsum = st.wsum;
		uint32_t last = st.last;
		for(const uint32_t p : chunk){
			if(p <= last) ascending = false;
			last = p;
			++n;
			sum += p;
			wsum += n * p;
		}
		st.count = n; st.sum = sum; st.wsum = wsum; st.last = last;
		flush(chunk.data(), chunk.size());
		chunk.clear();
		flush_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - f0).count();
	};

	// blocks: block i covers SIEVE_FIRST_PRIME + i*SIEVE_BLOCK .. bhi, its last odd number (at most maxp)
	const uint64_t nblocks = ((uint64_t)maxp - SIEVE_FIRST_PRIME) / SIEVE_BLOCK + 1;
	uint64_t bhi = SIEVE_FIRST_PRIME + (uint64_t)SIEVE_BLOCK - 2;
	if(bhi > maxp) bhi = maxp;
	uint64_t total = 0;
	bool done = false;
	while(!done){
		it.generate_next_primes();
		for(size_t i = 0; i < it.size_; ++i){
			const uint64_t p = it.primes_[i];
			if(p > maxp){ done = true; break; }
			while(p > bhi){		// p is past the block: record it
				seg_hi.push_back((uint32_t)bhi);
				seg_count.push_back((uint32_t)total);
				bhi += SIEVE_BLOCK;
				if(bhi > maxp) bhi = maxp;
			}
			chunk.push_back((uint32_t)p);
			++total;
			if(chunk.size() == chunk_len) flush_chunk();
		}
	}
	while(seg_hi.size() < nblocks){	// the blocks after the last prime
		seg_hi.push_back((uint32_t)bhi);
		seg_count.push_back((uint32_t)total);
		bhi += SIEVE_BLOCK;
		if(bhi > maxp) bhi = maxp;
	}
	if(!chunk.empty()) flush_chunk();

	st.ok = ascending && st.count == total && !seg_count.empty() && seg_count.back() == total;
	if(st.full)
		st.ok = st.ok && st.count == SIEVE_FULL_COUNT && st.sum == SIEVE_FULL_SUM && st.wsum == SIEVE_FULL_WSUM && st.last == SIEVE_FULL_LAST;
	st.gen_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - flush_sec;
	if(stats) *stats = st;
	return total;
}

// a count >= the number of table primes <= x, at most one block (SIEVE_BLOCK numbers) too many
static inline uint32_t sieve_count_le(const std::vector<uint32_t> &seg_hi, const std::vector<uint32_t> &seg_count, uint32_t x){
	if(seg_hi.empty() || x < SIEVE_FIRST_PRIME) return 0;
	size_t a = 0, b = seg_hi.size() - 1;
	while(a < b){
		const size_t mid = (a + b) >> 1;
		if(seg_hi[mid] >= x) b = mid; else a = mid + 1;
	}
	return seg_count[a];
}
