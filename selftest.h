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
	selftest.h - the self test (-s), included at the end of cl_ww.cpp.

	Each test case is a normal search (no checkpoint files) into TEST_RESULT_FILE, and it is checked on
	everything the search produces:

	* the number of candidates left by the sieve, the number of base-2 Euler-Jacobi PRPs, the 96-bit
	  checksum (the Wieferich and Wall-Sun-Sun quotient digits R1 of every PRP, so every PRP's test
	  is checked, not only the results), and the result count;
	* the result lines of the result file, one by one;
	* the end of the result file as finalizeResults writes it: "no results" only without results, then the
	  checksum line, the expected 96-bit checksum in hex, and no other lines.

	For most cases the expected values come from an independent CPU computation of the same range
	(selftest_reference): a sieve of Eratosthenes with the same rule as the GPU (an odd n is a candidate
	iff it has no prime factor q <= sieve limit with q < n), then GMP for every candidate (Euler-Jacobi,
	the Wieferich digit mod p^2, F(p - (5/p)) mod p^2 by a different method than the kernel, see
	gmp_verifyprime.cpp) and PARI for the primality of the results.  The ranges cover the sieve prime
	region (p < 2^32), 2^32, the 2^64 boundary (below: the candidates are the primes, above: also
	composites with all factors above 2^32), large p up to 2^96 - 1, tiny ranges, fixed small segment
	sizes (many segments, segment boundaries everywhere), and a range with so many results that the
	result array forces a checkpoint (the test checks that the results were gathered in two parts or more).  Two Wieferich primes, 1093 and 3511, are checked as known answers.
	A few large ranges (1e10 numbers) are too long for the CPU: their expected values are stored values of
	a verified run.

	One case (11 to 3e6) is also searched with a checkpoint resume (selftest_resume): the range up to about
	its middle, its final state written as a checkpoint of the whole range, lines added after the
	checkpointed results, then a search of the whole range that must resume from the checkpoint, repair the
	result file and give the same result as the CPU reference.  It uses its own checkpoint file names (TEST_STATE_FILENAME_A and
	B), so it never touches a work unit's checkpoint.

	The last test searches around each of the 378 known special instances of selftest_known.h,
	with one setup for all of them, and checks each window against its own CPU reference
	and the known result line (selftest_known).
*/

#include <atomic>
#include <string>
#include <thread>

struct selftest_case {
	const char *what;
	__uint128_t pmin, pmax;
	uint64_t threshold;
	uint64_t range;			// fixed segment range (multiple of BITMAP_RANGE), 0 = automatic
	bool cpu;			// expected values from the CPU reference
	// cpu == false: the expected values, stored from a verified run
	uint64_t results, sieved, primecount;
	uint32_t ck_hi, ck_mid, ck_lo;
	const char *known[3];		// result lines that must be in the result file (known answers), NULL ended
	bool split_results;		// the search must gather its results in at least two parts (a checkpoint before the end)
	bool resume;			// also run the checkpoint resume test on this range (selftest_resume)
};

struct selftest_expect {
	uint32_t sieve_limit;
	uint64_t sieved, primecount, results;
	__uint128_t checksum;		// mod 2^96
	std::vector<std::string> lines;	// sorted
	bool cpu_error;			// the CPU found a prime that fails the Wall-Sun-Sun congruence (impossible)
};

static const __uint128_t ST_M96 = (((__uint128_t)1) << 96) - 1;

static std::string selftest_hex96(__uint128_t x){
	char b[32];
	snprintf(b, sizeof(b), "%08x%08x%08x", (uint32_t)(x >> 64), (uint32_t)(x >> 32), (uint32_t)x);
	return b;
}

static unsigned selftest_threads(){
	unsigned t = std::thread::hardware_concurrency();
	return (t < 1) ? 1 : (t > 64 ? 64 : t);
}

/*
	CPU reference for the cases: one pass over the sieve primes for all of them, then GMP for every
	candidate, in threads.  PARI (one thread) for the primality of the PRPs with a result.
*/
static void selftest_reference(const std::vector<const selftest_case *> &cs, std::vector<selftest_expect> &ex,
		std::vector<std::vector<__uint128_t>> *candidates_out = NULL)	// the candidates, for a CPU test of the reference
{
	const size_t nc = cs.size();
	const unsigned nt = selftest_threads();
	std::vector<__uint128_t> base(nc);			// first odd number of the range
	std::vector<uint64_t> nodd(nc);				// odd numbers in the range
	std::vector<std::vector<uint8_t>> comp(nc);		// crossed off, per odd number
	uint32_t maxlimit = 0;

	ex.assign(nc, selftest_expect());
	for(size_t i = 0; i < nc; ++i){
		base[i] = cs[i]->pmin | 1;
		nodd[i] = (cs[i]->pmax > base[i]) ? (uint64_t)((cs[i]->pmax - base[i] + 1) / 2) : 0;
		comp[i].assign(nodd[i], 0);
		ex[i].sieve_limit = sieve_limit_for(cs[i]->pmax);
		if(ex[i].sieve_limit > maxlimit) maxlimit = ex[i].sieve_limit;
	}

	// cross off the odd multiples of q in case i, except q itself
	auto cross = [&](size_t i, uint32_t q){
		const __uint128_t b = base[i];
		const uint64_t r = (uint64_t)(b % q);		// one 128-bit modulo
		uint64_t d = r ? q - r : 0;			// b + d = 0 mod q
		if(d & 1) d += q;				// b + d odd
		uint64_t j = d >> 1;
		if(b + d == q) j += q;				// not q itself
		uint8_t *c = comp[i].data();
		const uint64_t n = nodd[i];
		for(; j < n; j += q) __atomic_store_n(&c[j], (uint8_t)1, __ATOMIC_RELAXED);
	};

	// 3..113: getsegprimes presieves 3..59 whatever the sieve limit, 61..113 are always in the table (the
	// same candidates as crossing them only up to the sieve limit, see the rule)
	for(uint32_t q = 3; q < SIEVE_FIRST_PRIME; q += 2){
		bool prime = true;
		for(uint32_t d = 3; d * d <= q; d += 2) if(q % d == 0){ prime = false; break; }
		if(!prime) continue;
		for(size_t i = 0; i < nc; ++i) cross(i, q);
	}

	// the table primes, generated as the GPU's table, in chunks shared by the threads
	std::vector<uint32_t> seg_hi, seg_count;
	sieve_stats sps;
	sieve_make_primes(maxlimit, (size_t)1 << 20, [&](const uint32_t *chunk, size_t count){
		std::vector<std::thread> th;
		for(unsigned t = 0; t < nt; ++t){
			th.emplace_back([&, t](){
				for(size_t k = t; k < count; k += nt){
					const uint32_t q = chunk[k];
					for(size_t i = 0; i < nc; ++i){
						if(q <= ex[i].sieve_limit) cross(i, q);
					}
				}
			});
		}
		for(auto &x : th) x.join();
	}, seg_hi, seg_count, &sps);
	if(!sps.ok){
		fprintf(stderr, "Error: the CPU reference's sieve primes to %u failed their check (%" PRIu64 " primes, sum %" PRIu64 ", last %u)\n", maxlimit, sps.count, sps.sum, sps.last);
		printf( "Error: the CPU reference's sieve primes to %u failed their check (%" PRIu64 " primes, sum %" PRIu64 ", last %u)\n", maxlimit, sps.count, sps.sum, sps.last);
		exit(EXIT_FAILURE);
	}

	// GMP for every candidate
	struct cand { __uint128_t p; int32_t type; int64_t quot; };
	for(size_t i = 0; i < nc; ++i){
		const selftest_case &c = *cs[i];
		std::vector<uint64_t> idx;
		for(uint64_t j = 0; j < nodd[i]; ++j) if(!comp[i][j]) idx.push_back(j);
		if(candidates_out){
			candidates_out->resize(nc);
			for(uint64_t j : idx) (*candidates_out)[i].push_back(base[i] + 2 * (__uint128_t)j);
		}
		std::vector<std::vector<cand>> found(nt);
		std::vector<uint64_t> prps(nt, 0);
		std::vector<__uint128_t> ck(nt, 0);
		std::vector<std::thread> th;
		for(unsigned t = 0; t < nt; ++t){
			th.emplace_back([&, t](){
				for(size_t k = t; k < idx.size(); k += nt){
					const __uint128_t p = base[i] + 2 * (__uint128_t)idx[k];
					wieferich_cpu_result_t w;
					gmp_wieferich_euler128(p, &w, c.threshold);
					if(!w.euler_pass) continue;		// not a PRP: the GPU stops here too
					++prps[t];
					wallsunsun_cpu_result_t s;
					gmp_wallsunsun_fibonacci128(p, &s, c.threshold);
					ck[t] = (ck[t] + w.r1 + s.r1) & ST_M96;
					if(w.special) found[t].push_back({ p, w.jacobi, w.quot });
					if(!s.fibonacci_pass) found[t].push_back({ p, 3, 0 });
					else if(s.special) found[t].push_back({ p, 2, s.quot });
				}
			});
		}
		for(auto &x : th) x.join();

		selftest_expect &e = ex[i];
		e.sieved = idx.size();
		e.primecount = 0;
		e.checksum = 0;
		for(unsigned t = 0; t < nt; ++t){
			e.primecount += prps[t];
			e.checksum = (e.checksum + ck[t]) & ST_M96;
		}
		// results: the prime PRPs (getResults drops the composite ones, type 3 included)
		std::vector<cand> all;
		for(auto &f : found) all.insert(all.end(), f.begin(), f.end());
		std::sort(all.begin(), all.end(), [](const cand &a, const cand &b){ return a.p < b.p; });
		__uint128_t last = 0;
		int last_prime = 0;
		for(const cand &r : all){
			if(r.p != last){ last = r.p; last_prime = pari_is_prime_u128(r.p); }
			if(!last_prime) continue;
			if(r.type == 3){ e.cpu_error = true; continue; }
			char line[160];
			format_result_line(line, sizeof(line), r.p, r.type, r.quot);
			e.lines.push_back(line);
		}
		std::sort(e.lines.begin(), e.lines.end());
		e.results = e.lines.size();
	}
}

#define P2(e) (((__uint128_t)1) << (e))

// the test cases
static std::vector<selftest_case> selftest_cases(){
	const uint64_t R = BITMAP_RANGE;	// smallest segment
	return {
		// known answers: the Wieferich primes below 4e6 are 1093 and 3511 (exhaustive searches), with
		// threshold 0 nothing else is a result
		{ "Wieferich primes, threshold 0", 11, 4000000, 0, 0, true, 0,0,0, 0,0,0,
		  { "1093 is a Wieferich prime", "3511 is a Wieferich prime", NULL }, false },
		// p among the sieve primes, every segment boundary in the small p region
		{ "11 to 3e6, segment 2^18", 11, 3000000, 1000, R, true, 0,0,0, 0,0,0, { NULL }, false, true },
		{ "2^32 -+ 4e6", P2(32) - 4000000, P2(32) + 4000000, 100000, 0, true, 0,0,0, 0,0,0, { NULL }, false },
		{ "2^32 -+ 4e6, segment 3*2^18", P2(32) - 4000000, P2(32) + 4000000, 100000, 3 * R, true, 0,0,0, 0,0,0, { NULL }, false },
		// threshold above p/2: every PRP is a Wieferich and a Wall-Sun-Sun result (two results per PRP),
		// 866156 results in 12 segments of 4*2^18, more than half the result array.  The results per segment
		// limit the kernel queue to at most 3 segments, so a batch wait sees the half full array before the
		// end and forces a checkpoint (the batch waits read the counters: the threshold is far above the limit
		// for markers, see search_range) (on a slow GPU the one-minute checkpoint can come first instead).
		// Either way the results and checksum of the search are gathered in at least two parts.
		{ "2^40 + 1.2e7, every PRP a result", P2(40), P2(40) + 12000000, P2(40), 4 * R, true, 0,0,0, 0,0,0, { NULL }, true },
		{ "2^52 - 6e6, odd pmax", P2(52) - 6000000, P2(52) - 1, P2(40), 0, true, 0,0,0, 0,0,0, { NULL }, false },
		// 2^64: below it the candidates are the primes, above it also composites with all factors > 2^32
		{ "2^64 - 8e6", P2(64) - 8000000, P2(64), P2(50), 0, true, 0,0,0, 0,0,0, { NULL }, false },
		{ "2^64 -+ 4e6, segment 5*2^18", P2(64) - 4000000, P2(64) + 4000000, P2(50), 5 * R, true, 0,0,0, 0,0,0, { NULL }, false },
		{ "2^64 + 8e6", P2(64), P2(64) + 8000000, P2(52), 0, true, 0,0,0, 0,0,0, { NULL }, false },
		{ "2^65 + 6e6, even pmin", P2(65) + 123456, P2(65) + 6123456, P2(54), 0, true, 0,0,0, 0,0,0, { NULL }, false },
		{ "2^72 + 6e6", P2(72) + 1, P2(72) + 6000001, P2(62), 0, true, 0,0,0, 0,0,0, { NULL }, false },
		{ "2^80 + 6e6, segment 7*2^18", P2(80) + 999, P2(80) + 6000999, P2(62), 7 * R, true, 0,0,0, 0,0,0, { NULL }, false },
		// windows around special instances found by a CPU search (and checked with Python's pow and
		// Miller-Rabin): at 2^88 a quotient within 2^62 (either of a prime's two) comes once per about 2^24 primes, so a range of a few
		// million numbers only has one where it is chosen
		{ "2^88 + 9.42e8 + 6e6", P2(88) + 942000000, P2(88) + 948000000, P2(62), 0, true, 0,0,0, 0,0,0,
		  { "309485009821345069670602421 is a Wieferich special instance (-1 -1690200188011438094 p)", NULL }, false },
		{ "2^96 - 6e6 to 2^96 - 1", P2(96) - 6000000, P2(96) - 1, P2(62), 0, true, 0,0,0, 0,0,0, { NULL }, false },
		// tiny ranges: a partial first and last word, one block
		{ "2^70 + 1 to 2^70 + 2001", P2(70) + 1, P2(70) + 2001, P2(62), 0, true, 0,0,0, 0,0,0, { NULL }, false },
		{ "2^90 + 1134370800, 400 numbers", P2(90) + 1134370800, P2(90) + 1134371200, 9223372036854775807ULL, 0, true, 0,0,0, 0,0,0,
		  { "1237940039285380276033495187 is a Wieferich special instance (-1 +5560558297219850949 p)", NULL }, false },
		// long ranges, the expected values stored from a verified run
		{ "2^96-1e10 to 2^96-1", P2(96) - 10000000000ULL, P2(96) - 1, 2000000000, 0, false,
		  0, 254444035ULL, 150283988ULL, 0x48830dc2, 0xfc4f5ef6, 0x64ae16d9, { NULL }, false },
		{ "2^65+3.12e12 to 2^65+3.13e12", P2(65) + 3120000000000ULL, P2(65) + 3130000000000ULL, 2000000000, 0, false,
		  1, 228792963ULL, 221963073ULL, 0x1a760d10, 0x559bb47a, 0x628477e6, { NULL }, false },
		{ "1e10 below 2^64", 18446743747057459311ULL, 18446743757057459311ULL, 2000000000, 0, false,
		  1, 225432281ULL, 225432281ULL, 0x0d6fb754, 0x017a337c, 0x23dea5a5, { NULL }, false },
		// the candidates are the primes: 455052511 primes below 1e10, less 2, 3, 5, 7
		{ "11 to 1e10", 11, 10000000000ULL, 400000, 0, false,
		  971152, 455052507ULL, 455052507ULL, 0x00000000, 0x1ed264b9, 0xfb3437b8, { NULL }, false },
	};
}

#undef P2

/*
	The known special instances (selftest_known.h): 378 primes
	from 2.6e17 to 1.8e19 with a Wieferich or Wall-Sun-Sun quotient A, |A| <= 1000, found by an earlier
	search.  Each one is searched in a window of KNOWN_WINDOW numbers with threshold 1000, all with one
	setup (search_setup), one fixed segment of BITMAP_RANGE per window.  p is the first number of every
	16th window, the last of the next one, and elsewhere at a position given by its bits.  The windows are
	far apart (the closest known instances are 3.3e13 apart), so each has exactly one known instance.

	A window lies below 2^64 and above the sieve limit, so its candidates are its primes.  The CPU
	reference for a window: its primes (small primes crossed off, then Miller-Rabin with bases that are
	deterministic below 2^64), and GMP for each of them, as selftest_reference.  The window must have
	exactly the known instance's result line in the CPU reference and in the GPU search, and the GPU must
	have the CPU's candidates, PRPs and checksum.
*/
struct selftest_known_instance {
	int32_t type;		// 1 or -1: Wieferich, the jacobi symbol (2/p); 2: Wall-Sun-Sun
	uint64_t p;
	int32_t quot;		// A, as the result line has it
};

#include "selftest_known.h"

#define KNOWN_WINDOW 20000		// numbers searched around each known instance
#define KNOWN_THRESHOLD 1000

static const size_t g_selftest_known_count = sizeof(g_selftest_known) / sizeof(g_selftest_known[0]);

struct selftest_known_window {
	size_t k;			// the known instance, g_selftest_known[k]
	__uint128_t pmin, pmax;		// the search, [pmin, pmax)
	selftest_expect ex;		// the CPU reference (sieve_limit is not used)
};

static std::vector<selftest_known_window> selftest_known_windows(){
	std::vector<selftest_known_window> w(g_selftest_known_count);
	for(size_t k = 0; k < g_selftest_known_count; ++k){
		const uint64_t p = g_selftest_known[k].p;
		uint64_t off;			// p - pmin
		if(k % 16 == 0) off = 0;					// p is the first number searched
		else if(k % 16 == 1) off = KNOWN_WINDOW - 1;			// p is the last (pmax = p + 1)
		else off = ((p * 0x9E3779B97F4A7C15ULL) >> 32) % KNOWN_WINDOW;	// anywhere in the window
		w[k].k = k;
		w[k].pmin = p - off;
		w[k].pmax = w[k].pmin + KNOWN_WINDOW;
	}
	return w;
}

static inline uint64_t selftest_mulmod64(uint64_t a, uint64_t b, uint64_t n){
	return (uint64_t)(((__uint128_t)a * b) % n);
}

// n odd, n > 37 and not a multiple of a prime up to 37: Miller-Rabin with bases that are deterministic below 2^64
static bool selftest_is_prime64(uint64_t n){
	static const uint64_t bases[7] = { 2, 325, 9375, 28178, 450775, 9780504, 1795265022 };
	uint64_t d = n - 1;
	int s = 0;
	while(!(d & 1)){ d >>= 1; ++s; }
	for(uint64_t a : bases){
		a %= n;
		if(a == 0) continue;
		uint64_t x = 1, b = a;
		for(uint64_t e = d; e; e >>= 1){
			if(e & 1) x = selftest_mulmod64(x, b, n);
			b = selftest_mulmod64(b, b, n);
		}
		if(x == 1 || x == n - 1) continue;
		bool composite = true;
		for(int r = 1; r < s && composite; ++r){
			x = selftest_mulmod64(x, x, n);
			if(x == n - 1) composite = false;
		}
		if(composite) return false;
	}
	return true;
}

// CPU reference of every window, the windows shared by the threads
static void selftest_known_reference(std::vector<selftest_known_window> &w){
	// the odd primes below 1024, crossed off before the Miller-Rabin test
	std::vector<uint32_t> small;
	for(uint32_t q = 3; q < 1024; q += 2){
		bool prime = true;
		for(uint32_t d = 3; d * d <= q; d += 2) if(q % d == 0){ prime = false; break; }
		if(prime) small.push_back(q);
	}

	const unsigned nt = selftest_threads();
	std::vector<std::thread> th;
	for(unsigned t = 0; t < nt; ++t){
		th.emplace_back([&, t](){
			std::vector<uint8_t> comp;
			for(size_t i = t; i < w.size(); i += nt){
				selftest_known_window &kw = w[i];
				selftest_expect &e = kw.ex;
				e = selftest_expect();
				const uint64_t base = (uint64_t)(kw.pmin | 1);	// first odd number
				const uint64_t nodd = (uint64_t)((kw.pmax - base + 1) / 2);
				comp.assign(nodd, 0);
				for(uint32_t q : small){
					const uint64_t r = base % q;
					uint64_t d = r ? q - r : 0;		// base + d = 0 mod q
					if(d & 1) d += q;			// base + d odd
					for(uint64_t j = d >> 1; j < nodd; j += q) comp[j] = 1;	// base > q: never q itself
				}
				for(uint64_t j = 0; j < nodd; ++j){
					if(comp[j]) continue;
					const uint64_t p = base + 2 * j;
					if(!selftest_is_prime64(p)) continue;
					++e.sieved;
					wieferich_cpu_result_t wr;
					gmp_wieferich_euler128(p, &wr, KNOWN_THRESHOLD);
					wallsunsun_cpu_result_t sr;
					gmp_wallsunsun_fibonacci128(p, &sr, KNOWN_THRESHOLD);
					if(!wr.euler_pass || !sr.fibonacci_pass){ e.cpu_error = true; continue; }	// a prime passes both
					++e.primecount;
					e.checksum = (e.checksum + wr.r1 + sr.r1) & ST_M96;
					char line[160];
					if(wr.special){
						format_result_line(line, sizeof(line), p, wr.jacobi, wr.quot);
						e.lines.push_back(line);
					}
					if(sr.special){
						format_result_line(line, sizeof(line), p, 2, sr.quot);
						e.lines.push_back(line);
					}
				}
				std::sort(e.lines.begin(), e.lines.end());
				e.results = e.lines.size();
			}
		});
	}
	for(auto &x : th) x.join();
}

// the result line of a known instance
static std::string selftest_known_line(size_t k){
	const selftest_known_instance &ki = g_selftest_known[k];
	char line[160];
	format_result_line(line, sizeof(line), ki.p, ki.type, ki.quot);
	return line;
}

#ifndef SELFTEST_REFERENCE_ONLY

// the result lines of a result file, sorted
static std::vector<std::string> selftest_read_lines(const char *file){
	std::vector<std::string> v;
	FILE *f = my_fopen(file, "r");
	if(f == NULL) return v;
	char line[512];
	while(fgets(line, sizeof(line), f) != NULL){
		line[strcspn(line, "\r\n")] = 0;
		if(strstr(line, " is a ") != NULL) v.push_back(line);
	}
	fclose(f);
	std::sort(v.begin(), v.end());
	return v;
}

/*
	The end of a result file as finalizeResults writes it after the result lines: "no results" if there are
	none, then the checksum line, here the expected checksum (not the search's own, so a wrong checksum
	line fails even when the search's checksum is right), and no other lines, every line ending in a newline.
	Returns "" if it is so, or what differs.
*/
static std::string selftest_check_end(const char *file, uint64_t results, __uint128_t checksum){
	FILE *f = my_fopen(file, "r");
	if(f == NULL) return "the result file cannot be opened";
	std::vector<std::string> other;		// the lines that are not result lines, in order
	bool after = false;			// a result line after another line
	bool unended = false;			// a line without its newline
	char line[512];
	while(fgets(line, sizeof(line), f) != NULL){
		const size_t len = strlen(line);
		if(!len || line[len-1] != '\n') unended = true;
		line[strcspn(line, "\r\n")] = 0;
		if(strstr(line, " is a ") != NULL){ if(!other.empty()) after = true; }
		else other.push_back(line);
	}
	fclose(f);
	std::vector<std::string> want;
	if(!results) want.push_back("no results");
	want.push_back(selftest_hex96(checksum));
	if(unended) return "a line of the result file has no newline";
	if(after) return "a result line after the end lines of the result file";
	if(other != want) return results ? "the result file does not end with the expected checksum line"
		: "the result file does not end with \"no results\" and the expected checksum line";
	return "";
}

// p of a result line ("<p> is a ...")
static __uint128_t selftest_line_p(const std::string &line){
	__uint128_t p = 0;
	const char *rest = NULL;
	if(!parse_result_p(line.c_str(), &p, &rest)) return 0;
	return p;
}

/*
	Checkpoint resume, as a work unit stopped and started again.  A search of [pmin, mid) of case c, mid the
	p of the first result past the middle of the range, so there are segments and results on both sides
	(results are denser at small p); its final state is written (with the program's
	write_state) as the checkpoint a search of [pmin, pmax) would leave at p = mid: the counts and the
	checksum at a point do not depend on the segments, and the sieve depth does not change the candidates
	below 2^64 (they are the primes).  After the checkpointed results the result file then has the first
	search's last line (its checksum line), and a result line of a later p and a partly written line are
	appended, as if the program had stopped while writing them.  Then a search of [pmin, pmax) resumes from
	the checkpoint at start-up and runs the rest in the normal loop: it must check the result file, remove
	those three lines, find the rest of the results, and end with the CPU reference's candidates,
	PRPs, checksum and result lines, and with the checksum line.  Nothing in the search loop is changed
	for the test.  Prints one PASS/FAIL line and returns true if it passed.
*/
static bool selftest_resume(oclDevice hardware, workStatus & st, searchData & sd, const selftest_case &c,
		const selftest_expect &e, int caseno, int testno){

	const auto t0 = std::chrono::steady_clock::now();
	std::vector<std::string> why;

	// mid: the p of the first result at or past the middle of the range, or the middle without one
	const __uint128_t half = c.pmin + (c.pmax - c.pmin) / 2;
	__uint128_t mid = 0;
	for(const auto &l : e.lines){
		const __uint128_t p = selftest_line_p(l);
		if(p >= half && (mid == 0 || p < mid)) mid = p;
	}
	if(mid <= c.pmin || mid >= c.pmax) mid = half;

	// the CPU reference's lines below mid, and the first line at or above it
	std::vector<std::string> want1;
	std::string later;
	__uint128_t later_p = 0;
	for(const auto &l : e.lines){
		const __uint128_t p = selftest_line_p(l);
		if(p < mid) want1.push_back(l);
		else if(later.empty() || p < later_p){ later = l; later_p = p; }
	}
	std::sort(want1.begin(), want1.end());

	remove(TEST_STATE_FILENAME_A);
	remove(TEST_STATE_FILENAME_B);
	sd.result_file = TEST_RESULT_FILE;
	sd.test_range = c.range;
	sd.test_resume = false;

	// the first half
	reset_st(st);
	st.threshold = c.threshold;
	st.pmin = c.pmin;
	st.pmax = mid;
	g_quiet = true;
	cl_ww(hardware, st, sd);
	g_quiet = false;
	if(selftest_read_lines(TEST_RESULT_FILE) != want1 || st.resultcount != want1.size())
		why.push_back("the search to the checkpoint did not give the CPU reference's results below it");

	// its state as the checkpoint of the whole range at p = mid
	workStatus ck = st;
	ck.pmax = c.pmax;
	sd.write_state_a_next = true;
	if(!write_state(ck, sd)){
		fprintf(stderr, "Error: self test: cannot write %s\n", TEST_STATE_FILENAME_A);
		printf("Error: self test: cannot write %s\n", TEST_STATE_FILENAME_A);
		exit(EXIT_FAILURE);
	}

	// a line written after the checkpoint and a partly written line (no newline)
	{
		FILE *f = my_fopen(TEST_RESULT_FILE, "a");
		if(f == NULL){
			fprintf(stderr, "Error: self test: cannot write %s\n", TEST_RESULT_FILE);
			printf("Error: self test: cannot write %s\n", TEST_RESULT_FILE);
			exit(EXIT_FAILURE);
		}
		if(!later.empty()) fprintf(f, "%s\n", later.c_str());
		char buf[40];
		fprintf(f, "%s is a Wief", uint128_to_str(mid | 1, buf));
		fclose(f);
	}

	// the whole range, resumed from the checkpoint
	reset_st(st);
	st.threshold = c.threshold;
	st.pmin = c.pmin;
	st.pmax = c.pmax;
	sd.test_resume = true;
	g_quiet = true;
	cl_ww(hardware, st, sd);
	g_quiet = false;
	sd.test_resume = false;
	const __uint128_t resumed_p = sd.test_resumed_p;
	sd.test_range = 0;
	remove(TEST_STATE_FILENAME_A);
	remove(TEST_STATE_FILENAME_B);

	const __uint128_t got_ck = ((__uint128_t)st.checksum.hi << 64) | ((__uint128_t)st.checksum.mid << 32) | st.checksum.lo;
	const std::vector<std::string> got_lines = selftest_read_lines(TEST_RESULT_FILE);
	if(resumed_p != mid) why.push_back("the second search did not resume from the checkpoint");
	if(st.sieved != e.sieved) why.push_back("candidates");
	if(st.primecount != e.primecount) why.push_back("PRPs");
	if(got_ck != e.checksum) why.push_back("checksum");
	if(st.resultcount != e.results) why.push_back("result count");
	if(got_lines != e.lines) why.push_back("result lines");
	const std::string end = selftest_check_end(TEST_RESULT_FILE, e.results, e.checksum);
	if(!end.empty()) why.push_back(end);
	const bool ok = why.empty();

	const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	char what[64], buf[40];
	snprintf(what, sizeof(what), "checkpoint resume of test %d", caseno);
	msg("  Test %2d  %-36s %s  %" PRIu64 " candidates, %" PRIu64 " PRPs, %" PRIu64 " results (%.1f s)\n",
		testno, what, ok ? "PASS" : "FAIL", st.sieved, st.primecount, st.resultcount, sec);
	if(!ok){
		std::string w;
		for(auto &x : why) w += (w.empty() ? "" : ", ") + x;
		msg("           %s, checkpoint at p = %s\n", c.what, uint128_to_str(mid, buf));
		msg("           differs: %s\n", w.c_str());
		msg("           got      candidates %" PRIu64 ", PRPs %" PRIu64 ", results %" PRIu64 " (%zu lines), checksum %s\n",
			st.sieved, st.primecount, st.resultcount, got_lines.size(), selftest_hex96(got_ck).c_str());
		msg("           expected candidates %" PRIu64 ", PRPs %" PRIu64 ", results %" PRIu64 ", checksum %s\n",
			e.sieved, e.primecount, e.results, selftest_hex96(e.checksum).c_str());
	}
	return ok;
}

/*
	The known special instances (see selftest_known_windows): the CPU reference of every window, then one
	setup for all of them (threshold 1000, sieve primes up to sqrt of the last window's end, a fixed segment
	of BITMAP_RANGE) and a search of each window.  Prints one PASS/FAIL line, and what differs for up to 10
	failed windows.  Returns true if every window passed.
*/
static bool selftest_known(oclDevice hardware, workStatus & st, searchData & sd, int testno){

	const auto t0 = std::chrono::steady_clock::now();
	std::vector<selftest_known_window> w = selftest_known_windows();
	selftest_known_reference(w);
	const double cpu_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

	reset_st(st);
	st.threshold = KNOWN_THRESHOLD;
	st.pmin = w.front().pmin;
	st.pmax = w.front().pmax;
	for(const auto &kw : w){
		if(kw.pmin < st.pmin) st.pmin = kw.pmin;
		if(kw.pmax > st.pmax) st.pmax = kw.pmax;
	}
	sd.result_file = TEST_RESULT_FILE;
	sd.test_range = BITMAP_RANGE;

	progData pd = {};
	g_quiet = true;			// the searches' own reports are not shown
	setupSearch(st, sd);
	search_setup(pd, st, sd, hardware);

	uint64_t sieved = 0, prps = 0, results = 0;
	int failed = 0;
	std::vector<std::string> report;	// what differs, for the first 10 failed windows
	for(const selftest_known_window &kw : w){
		const selftest_expect &e = kw.ex;
		const std::string known = selftest_known_line(kw.k);

		st.pmin = kw.pmin;
		st.pmax = kw.pmax;
		st.p = kw.pmin;
		st.sieved = st.primecount = st.resultcount = 0;
		st.checksum.lo = st.checksum.mid = st.checksum.hi = 0;
		FILE *f = my_fopen(TEST_RESULT_FILE, "w");
		if(f == NULL){
			fprintf(stderr, "Error: cannot open %s\n", TEST_RESULT_FILE);
			printf("Error: cannot open %s\n", TEST_RESULT_FILE);
			exit(EXIT_FAILURE);
		}
		fclose(f);

		search_range(pd, st, sd, hardware);

		const __uint128_t got_ck = ((__uint128_t)st.checksum.hi << 64) | ((__uint128_t)st.checksum.mid << 32) | st.checksum.lo;
		const std::vector<std::string> got_lines = selftest_read_lines(TEST_RESULT_FILE);
		sieved += st.sieved;
		prps += st.primecount;
		results += st.resultcount;

		std::vector<std::string> why;
		if(e.cpu_error) why.push_back("the CPU reference found a prime failing the Euler-Jacobi or Wall-Sun-Sun congruence");
		if(e.lines.size() != 1 || e.lines[0] != known) why.push_back("the CPU reference's result lines are not the known instance");
		if(st.sieved != e.sieved) why.push_back("candidates");
		if(st.primecount != e.primecount) why.push_back("PRPs");
		if(got_ck != e.checksum) why.push_back("checksum");
		if(st.resultcount != 1) why.push_back("result count");
		if(got_lines.size() != st.resultcount) why.push_back("result file lines vs result count");
		if(got_lines.size() != 1 || got_lines[0] != known) why.push_back("result lines");
		const std::string end = selftest_check_end(TEST_RESULT_FILE, 1, e.checksum);
		if(!end.empty()) why.push_back(end);
		if(why.empty()) continue;

		if(++failed > 10) continue;
		char a[40], b[40], c[40];
		std::string s = std::string("           p ") + uint128_to_str(g_selftest_known[kw.k].p, a) + ", search " +
			uint128_to_str(kw.pmin, b) + " to " + uint128_to_str(kw.pmax, c) + "\n           differs: ";
		for(size_t i = 0; i < why.size(); ++i) s += (i ? ", " : "") + why[i];
		char line[256];
		snprintf(line, sizeof(line), "\n           got      candidates %" PRIu64 ", PRPs %" PRIu64 ", results %" PRIu64 " (%zu lines), checksum %s",
			st.sieved, st.primecount, st.resultcount, got_lines.size(), selftest_hex96(got_ck).c_str());
		s += line;
		snprintf(line, sizeof(line), "\n           expected candidates %" PRIu64 ", PRPs %" PRIu64 ", results 1, checksum %s",
			e.sieved, e.primecount, selftest_hex96(e.checksum).c_str());
		s += line;
		s += "\n           known    " + known;
		for(const auto &l : e.lines) if(l != known) s += "\n           CPU      " + l;
		for(const auto &l : got_lines) if(l != known) s += "\n           GPU      " + l;
		report.push_back(s);
	}
	cleanup(pd, sd, st);
	g_quiet = false;
	sd.test_range = 0;

	const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	char what[64];
	snprintf(what, sizeof(what), "%zu known special instances", w.size());
	msg("  Test %2d  %-36s %s  %" PRIu64 " candidates, %" PRIu64 " PRPs, %" PRIu64 " results (%.1f s, CPU reference %.1f s)\n",
		testno, what, failed ? "FAIL" : "PASS", sieved, prps, results, sec, cpu_sec);
	if(failed){
		msg("           %d of %zu windows of %d numbers failed\n", failed, w.size(), KNOWN_WINDOW);
		for(const auto &s : report) msg("%s\n", s.c_str());
		if(failed > 10) msg("           (the first 10 shown)\n");
	}
	return failed == 0;
}

void run_test( oclDevice hardware, workStatus & st, searchData & sd ){

	const std::vector<selftest_case> cases = selftest_cases();
	const int ncases = (int)cases.size();

	// the CPU reference once per range and threshold (a range searched with two segment sizes shares it)
	std::vector<const selftest_case *> cpu_cases;
	std::vector<int> ref_of(ncases, -1);
	for(int i = 0; i < ncases; ++i){
		if(!cases[i].cpu) continue;
		for(size_t j = 0; j < cpu_cases.size(); ++j){
			if(cpu_cases[j]->pmin == cases[i].pmin && cpu_cases[j]->pmax == cases[i].pmax && cpu_cases[j]->threshold == cases[i].threshold) ref_of[i] = (int)j;
		}
		if(ref_of[i] < 0){ ref_of[i] = (int)cpu_cases.size(); cpu_cases.push_back(&cases[i]); }
	}

	// the searches, the checkpoint resume tests, then the known special instances as one more test
	int nresume = 0, ncpu = 0, nknown = 0;
	std::string split_tests, resume_tests;		// test numbers, "5" or "5, 7"
	for(int i = 0; i < ncases; ++i){
		const selftest_case &c = cases[i];
		if(c.cpu) ++ncpu;
		if(c.known[0]) ++nknown;
		if(c.split_results) split_tests += (split_tests.empty() ? "" : ", ") + std::to_string(i + 1);
		if(c.resume && c.cpu){
			++nresume;
			resume_tests += (resume_tests.empty() ? "" : ", ") + std::to_string(i + 1);
		}
	}
	const int ntests = ncases + nresume + 1;
	msg("\nSelf test of %d searches (%zu ranges checked against a CPU computation), %d checkpoint resume and %zu known special instances\n",
		ncases, cpu_cases.size(), nresume, g_selftest_known_count);

	// what is tested
	msg("  Each search is checked on\n");
	msg("    candidates   the numbers left by the sieve\n");
	msg("    PRPs         the base-2 Euler-Jacobi probable primes among them\n");
	msg("    checksum     the sum mod 2^96 of the Wieferich and Wall-Sun-Sun quotient digits of every PRP,\n");
	msg("                 so every PRP's tests are checked, not only the results\n");
	msg("    results      the result count, and with a CPU computation each result line of the result file\n");
	msg("    file end     \"no results\" only without results, then the expected checksum line\n");
	msg("  Expected values: an independent CPU computation (sieve, GMP tests, PARI primality) for %d searches", ncpu);
	if(ncases > ncpu) msg(",\n  stored values of a verified run for %d long ranges", ncases - ncpu);
	msg(".\n");
	if(nknown) msg("  %d of the searches must also have known result lines (Wieferich primes, special instances).\n", nknown);
	if(!split_tests.empty())
		msg("  Test %s: so many results that a checkpoint must come before the end.\n", split_tests.c_str());
	if(nresume)
		msg("  Test %d%s: checkpoint resume of test %s: search to about the middle, save a checkpoint there, add\n"
		    "  lines to the result file, then resume the whole range: it must remove them and match the CPU.\n",
			ncases + 1, (nresume > 1) ? " on" : "", resume_tests.c_str());
	msg("  Test %d: a window of %d numbers around each known special instance, checked against\n"
	    "  a CPU computation and the known result line.\n", ntests, KNOWN_WINDOW);
	msg("\n");
	const auto start = std::chrono::steady_clock::now();

	std::vector<selftest_expect> ex;
	{
		const auto t0 = std::chrono::steady_clock::now();
		selftest_reference(cpu_cases, ex);
		uint64_t c = 0, p = 0, r = 0;
		for(auto &e : ex){ c += e.sieved; p += e.primecount; r += e.results; }
		msg("  CPU reference      %" PRIu64 " candidates, %" PRIu64 " PRPs, %" PRIu64 " results (%u threads, %.1f s)\n",
			c, p, r, selftest_threads(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
	}

	int failed = 0;
	for(int i = 0; i < ncases; ++i){
		const selftest_case &c = cases[i];
		selftest_expect e;
		if(c.cpu) e = ex[ref_of[i]];
		else{
			e.sieve_limit = 0;
			e.sieved = c.sieved;
			e.primecount = c.primecount;
			e.results = c.results;
			e.checksum = ((__uint128_t)c.ck_hi << 64) | ((__uint128_t)c.ck_mid << 32) | c.ck_lo;
			e.cpu_error = false;
		}

		reset_st(st);
		st.threshold = c.threshold;
		st.pmin = c.pmin;
		st.pmax = c.pmax;
		sd.result_file = TEST_RESULT_FILE;
		sd.test_range = c.range;

		const auto t0 = std::chrono::steady_clock::now();
		g_quiet = true;			// the search's own report is not shown, the self test prints its own
		cl_ww(hardware, st, sd);
		g_quiet = false;
		const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

		const __uint128_t got_ck = ((__uint128_t)st.checksum.hi << 64) | ((__uint128_t)st.checksum.mid << 32) | st.checksum.lo;
		const std::vector<std::string> got_lines = selftest_read_lines(TEST_RESULT_FILE);

		std::vector<std::string> why;
		if(e.cpu_error) why.push_back("the CPU reference found a prime failing the Wall-Sun-Sun congruence");
		if(c.cpu && sd.sieve_limit != e.sieve_limit) why.push_back("sieve limit differs from the reference's");
		if(st.sieved != e.sieved) why.push_back("candidates");
		if(st.primecount != e.primecount) why.push_back("PRPs");
		if(got_ck != e.checksum) why.push_back("checksum");
		if(st.resultcount != e.results) why.push_back("result count");
		if(got_lines.size() != st.resultcount) why.push_back("result file lines vs result count");
		if(c.split_results && !sd.search_checkpoints) why.push_back("no checkpoint before the end of the search");
		const std::string end = selftest_check_end(TEST_RESULT_FILE, e.results, e.checksum);
		if(!end.empty()) why.push_back(end);
		if(c.cpu && got_lines != e.lines) why.push_back("result lines");
		for(int k = 0; k < 3 && c.known[k]; ++k){
			if(!std::binary_search(got_lines.begin(), got_lines.end(), std::string(c.known[k]))){
				why.push_back(std::string("missing known result \"") + c.known[k] + "\"");
			}
		}
		const bool ok = why.empty();

		msg("  Test %2d  %-36s %s  %" PRIu64 " candidates, %" PRIu64 " PRPs, %" PRIu64 " results (%.1f s)\n",
			i + 1, c.what, ok ? "PASS" : "FAIL", st.sieved, st.primecount, st.resultcount, sec);
		if(!ok){
			++failed;
			std::string w;
			for(auto &s : why) w += (w.empty() ? "" : ", ") + s;
			msg("           differs: %s\n", w.c_str());
			msg("           got      candidates %" PRIu64 ", PRPs %" PRIu64 ", results %" PRIu64 " (%zu lines), checksum %s\n",
				st.sieved, st.primecount, st.resultcount, got_lines.size(), selftest_hex96(got_ck).c_str());
			msg("           expected candidates %" PRIu64 ", PRPs %" PRIu64 ", results %" PRIu64 ", checksum %s%s\n",
				e.sieved, e.primecount, e.results, selftest_hex96(e.checksum).c_str(), c.cpu ? "" : " (stored values)");
			if(c.cpu){
				// the first differing result lines
				int shown = 0;
				size_t a = 0, b = 0;
				while((a < got_lines.size() || b < e.lines.size()) && shown < 8){
					if(b >= e.lines.size() || (a < got_lines.size() && got_lines[a] < e.lines[b])){
						msg("           extra    %s\n", got_lines[a++].c_str()); ++shown;
					}
					else if(a >= got_lines.size() || e.lines[b] < got_lines[a]){
						msg("           missing  %s\n", e.lines[b++].c_str()); ++shown;
					}
					else{ ++a; ++b; }
				}
			}
		}
	}
	sd.test_range = 0;

	int testno = ncases;
	for(int i = 0; i < ncases; ++i){
		if(!cases[i].resume || !cases[i].cpu) continue;	// needs the CPU reference
		if(!selftest_resume(hardware, st, sd, cases[i], ex[ref_of[i]], i + 1, ++testno)) ++failed;
	}

	if(!selftest_known(hardware, st, sd, ++testno)) ++failed;
	remove(TEST_RESULT_FILE);

	const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
	if(failed){
		msg("Self test FAILED: %d of %d tests failed (%.1f s)\n", failed, ntests, sec);
		boinc_finish(EXIT_FAILURE);
	}
	msg("All %d test cases completed successfully (%.1f s)\n", ntests, sec);
}

#endif	// SELFTEST_REFERENCE_ONLY
