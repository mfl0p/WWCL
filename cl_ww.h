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
	cl_ww.h
*/

#ifndef CL_WW_H
#define CL_WW_H

#include <stdint.h>
#include <chrono>
#include "ocl.h"

// CPU results (gmp_verifyprime.cpp).  quot is meaningful only when special is set: a quotient within the
// threshold.  0 is then a Wieferich or Wall-Sun-Sun prime, so it must never be read from a test without it.
typedef struct {
	int64_t quot;
	int32_t euler_pass;	// 2^((p-1)/2) = jacobi mod p
	int32_t jacobi;		// (2/p)
	int32_t special;	// |quot| <= threshold
	__uint128_t r1;		// the quotient digit R1 (0 <= R1 < p), what the GPU adds to the checksum
} wieferich_cpu_result_t;

typedef struct {
	int64_t quot;
	int32_t fibonacci_pass;	// F(p - (5/p)) = 0 mod p
	int32_t special;	// |quot| <= threshold
	__uint128_t r1;		// the second p-radix digit of F(p - (5/p)) mod p^2, also when the pass fails
} wallsunsun_cpu_result_t;

typedef struct {
	uint32_t lo;
	uint32_t mid;
	uint32_t hi;
} cl_uint96_t;

typedef struct {
	cl_long special;
	cl_int type;
	cl_uint lo;
	cl_uint mid;
	cl_uint hi;
} result;

// g_primecount words: [0] candidates in the segment (getsegprimes), [1] the largest [0] of a segment since
// the checkpoint (wieferich), [2] results since the checkpoint, [3] PRPs in the segment (wieferich, for wallsunsun)
#define PRIMECOUNT_WORDS 4

// Segment size: candidates (the numbers wieferich tests) per compute unit in each segment, each kernel
// launched once per segment
#define PRIMES_PER_CU 65536

// Checkpoint format and search version.  Increase it whenever the checkpoint layout (workStatus),
// the search (the sieve, the tests, which results are written) or the checksum definition changes:
// a checkpoint written by another version is then not used, and the work unit starts again instead
// of mixing two versions' results and checksums.
#define CHECKPOINT_VERSION 1
#define STATE_FILENAME_A "stateA.ckp"		// the two checkpoint files, written in turn
#define STATE_FILENAME_B "stateB.ckp"
// the self test's (its checkpoint resume test): other names, so it never touches a work unit's checkpoint in the same directory
#define TEST_STATE_FILENAME_A "wwcl_selftest_stateA.ckp"
#define TEST_STATE_FILENAME_B "wwcl_selftest_stateB.ckp"

// the self test's result file: its own name, so it never touches a work unit's
#define TEST_RESULT_FILE "wwcl_selftest_results.txt"

typedef struct {
	uint32_t version;	// CHECKPOINT_VERSION of the program that wrote the checkpoint
	uint32_t scaled;	// 1: automatic threshold, scaled with p (pmin >= 2^64); 0: one threshold for every p
	__uint128_t pmin, pmax, p;
	uint64_t primecount, resultcount, last_trickle, state_sum, sieved, threshold;
	cl_uint96_t checksum;
} workStatus;

typedef struct {
	uint32_t computeunits, numresults, psize, disable_nv_asm;
	uint32_t sieve_limit;	// largest sieve prime bound, min(2^32-1, sqrt(pmax-1))
	uint32_t nsp, nmed;	// table sieve primes (61..sieve_limit), and how many are crossed off in local memory
	uint64_t maxalloc, global_mem;
	uint32_t range_primes;	// candidates per segment: PRIMES_PER_CU per compute unit, less if the device's memory is too small (0 with a fixed range)
	const char *cand_limit;	// the device limit that lowered range_primes, or NULL
	uint32_t search_checkpoints;	// checkpoints before the end of this search, timed or forced by a half full result array (the self test checks them)
	uint64_t range_max;	// largest segment range (size of the sieve bit array)
	uint64_t test_range;	// self test: a fixed segment range (multiple of BITMAP_RANGE) instead of the automatic one, 0 = automatic
	double cand_frac;	// largest fraction of a range left by the sieve, with margin (candidate array size)
	bool test, write_state_a_next, static_threshold;
	bool test_resume;	// self test (checkpoint resume test): resume from a checkpoint file at start-up, as a normal run does
	__uint128_t test_resumed_p;	// self test: p of the checkpoint the search resumed from (0: started from the beginning)
	const char *result_file;
	std::chrono::steady_clock::time_point program_start;	// start of main(), for the initialization time
} searchData;

typedef struct {
	cl_mem d_result;
	cl_mem d_cksum;
	cl_mem d_total_pcnt;
	cl_mem d_primecount;
	cl_mem d_offset;
	cl_mem d_prime;
	cl_mem d_sp;		// sieve prime table, uint p (61 <= p <= sieve_limit)
	cl_mem d_j0;		// first segment bit of each medium sieve prime
	cl_mem d_bits;		// large sieve prime bits of a segment
	oclKernel clearresult, getsegprimes, sievelarge, clearn, wieferich, wallsunsun;
} progData;

void cl_ww( oclDevice hardware, workStatus & st, searchData & sd );
bool write_state( workStatus & st, searchData & sd );	// the next checkpoint file (A or B), from st
void run_test( oclDevice hardware, workStatus & st, searchData & sd );

// PARI for the primality checks of results (cl_ww.cpp), started once by main()
void ww_pari_init();
void ww_pari_close();

void gmp_wieferich_euler128(__uint128_t p, wieferich_cpu_result_t *out, uint64_t threshold);
void gmp_wallsunsun_fibonacci128(__uint128_t p, wallsunsun_cpu_result_t *out, uint64_t threshold);

#endif
