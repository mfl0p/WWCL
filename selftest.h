/*
	selftest.h - the self test (-s), included at the end of cl_ww.cpp.

	Each test case is a normal search (no checkpoint files) into TEST_RESULT_FILE, and it is checked on
	everything the search produces:

	* the number of candidates left by the sieve, the number of base-2 Euler-Jacobi PRPs, the 96-bit
	  checksum (the Wieferich and Wall-Sun-Sun quotient digits R1 of every PRP, so every PRP's test
	  is checked, not only the results), and the result count;
	* the result lines of the result file, one by one.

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
		std::vector<std::vector<__uint128_t>> *candidates_out = NULL)	// the candidates, for emu/test_selftest_ref.cpp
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
		{ "11 to 3e6, segment 2^18", 11, 3000000, 1000, R, true, 0,0,0, 0,0,0, { NULL }, false },
		{ "2^32 -+ 4e6", P2(32) - 4000000, P2(32) + 4000000, 100000, 0, true, 0,0,0, 0,0,0, { NULL }, false },
		{ "2^32 -+ 4e6, segment 3*2^18", P2(32) - 4000000, P2(32) + 4000000, 100000, 3 * R, true, 0,0,0, 0,0,0, { NULL }, false },
		// threshold above p/2: every PRP is a Wieferich and a Wall-Sun-Sun result (two results per PRP),
		// 866156 results in 12 segments of 4*2^18, more than half the result array.  The results per segment
		// limit the kernel queue to at most 3 segments, so a batch wait sees the half full array before the
		// end and forces a checkpoint (on a slow GPU the one-minute checkpoint can come first instead).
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

	msg("\nSelf test of %d searches (%zu ranges checked against a CPU computation)\n", ncases, cpu_cases.size());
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
	remove(TEST_RESULT_FILE);

	const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
	if(failed){
		msg("Self test FAILED: %d of %d tests failed (%.1f s)\n", failed, ncases, sec);
		boinc_finish(EXIT_FAILURE);
	}
	msg("All %d test cases completed successfully (%.1f s)\n", ncases, sec);
}

#endif	// SELFTEST_REFERENCE_ONLY
