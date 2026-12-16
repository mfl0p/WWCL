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
	gmp_verifyprime.cpp

	CPU check of the GPU results with GMP, mod p^2, p < 2^96 an odd prime (p > 5 for Wall-Sun-Sun).

	Both tests compute a value X mod p^2 that is 0 mod p for every prime p, and write it in p-radix form
	X = R0 + p*R1 (0 <= R0, R1 < p).  R0 == 0 is the "pass" (a property of primes), R1 the quotient, 0 for
	a Wieferich or Wall-Sun-Sun prime.  The GPU kernels compute the same R1 (wieferich.cl, wallsunsun.cl).

	A result is reported when R1 or p - R1 is at most the threshold: the "special instance" with the
	signed quotient +R1 or -(p - R1), the smaller in absolute value (they cannot be equal, p is odd).
*/

#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#include "gmpwin.h"
#else
#include "gmp.h"
#endif

#include "cl_ww.h"

// 64 and 128-bit integers to and from GMP, independent of the size of long (32-bit on Windows)
static void mpz_set_u128(mpz_t z, const __uint128_t x)
{
	const uint64_t w[2] = { (uint64_t)x, (uint64_t)(x >> 64) };
	mpz_import(z, 2, -1, sizeof(w[0]), 0, 0, w);
}

static void mpz_set_u64(mpz_t z, const uint64_t x)
{
	mpz_import(z, 1, -1, sizeof(x), 0, 0, &x);
}

static __uint128_t mpz_get_u128(const mpz_t z)
{
	uint64_t w[2] = { 0, 0 };
	mpz_export(w, NULL, -1, sizeof(w[0]), 0, 0, z);
	return ((__uint128_t)w[1] << 64) | w[0];
}

// x < 2^64 (the caller checks)
static uint64_t mpz_get_u64(const mpz_t z)
{
	uint64_t x = 0;
	mpz_export(&x, NULL, -1, sizeof(x), 0, 0, z);
	return x;
}

/*
	X mod p^2 (0 <= X < p^2) in p-radix form: pass = (R0 == 0), and the signed quotient if R1 or p - R1 is
	at most the threshold.  Returns true for a special instance.  r1 = R1 also when the pass fails (the
	GPU checksum of Wall-Sun-Sun uses it).  t is a scratch variable.
*/
static bool p_radix_quotient(const mpz_t X, const mpz_t P, const uint64_t threshold, int32_t *pass, int64_t *quot,
		__uint128_t *r1, mpz_t R0, mpz_t R1, mpz_t t)
{
	mpz_fdiv_qr(R1, R0, X, P);
	*r1 = mpz_get_u128(R1);
	*pass = (mpz_sgn(R0) == 0);
	*quot = 0;
	if(!*pass) return false;

	// R1 <= threshold or p - R1 <= threshold.  threshold < 2^63 (-t is limited to 1000 * 2^32, the self
	// test uses up to 2^63 - 1), so the quotient fits an int64_t.
	mpz_set_u64(t, threshold);
	const bool pos = (mpz_cmp(R1, t) <= 0);
	mpz_sub(R0, P, R1);			// p - R1, R0 is free
	const bool neg = (mpz_cmp(R0, t) <= 0);
	if(!pos && !neg) return false;
	*quot = (neg && (!pos || mpz_cmp(R0, R1) < 0)) ? -(int64_t)mpz_get_u64(R0) : (int64_t)mpz_get_u64(R1);
	return true;
}

/*
	Wieferich (Euler-Jacobi base 2):  2^((p-1)/2) = jacobi + p*R1 (mod p^2), jacobi = (2/p).
	X = 2^((p-1)/2) - jacobi mod p^2.

	R1 is the half-exponent quotient, 0 for a Wieferich prime.  (The Fermat quotient (2^(p-1) - 1)/p is
	2*jacobi*R1 mod p: squaring jacobi + p*R1 gives 1 + 2*jacobi*p*R1 mod p^2.)
*/
void gmp_wieferich_euler128(__uint128_t p, wieferich_cpu_result_t *out, uint64_t threshold)
{
	mpz_t P, P2, E, X, R0, R1, t;
	mpz_inits(P, P2, E, X, R0, R1, t, NULL);

	mpz_set_u128(P, p);
	mpz_mul(P2, P, P);
	mpz_fdiv_q_2exp(E, P, 1);		// (p - 1)/2, p odd

	mpz_set_ui(X, 2);
	mpz_powm(X, X, E, P2);			// 2^((p-1)/2) mod p^2, in [1, p^2)

	// (2/p) = +1 if p = 1, 7 mod 8, -1 if p = 3, 5 mod 8
	const uint32_t pmod8 = (uint32_t)(p & 7);
	const int32_t jacobi = (pmod8 == 3U || pmod8 == 5U) ? -1 : 1;

	// X - jacobi mod p^2: X >= 1 so X - 1 >= 0, and X + 1 <= p^2 (= p^2 only if X = p^2 - 1)
	if(jacobi > 0) mpz_sub_ui(X, X, 1);
	else{
		mpz_add_ui(X, X, 1);
		if(mpz_cmp(X, P2) == 0) mpz_set_ui(X, 0);
	}

	memset(out, 0, sizeof(*out));
	out->jacobi = jacobi;
	out->special = p_radix_quotient(X, P, threshold, &out->euler_pass, &out->quot, &out->r1, R0, R1, t);

	mpz_clears(P, P2, E, X, R0, R1, t, NULL);
}

/*
	F_n mod m, n >= 1, with two squarings per bit (as GMP's mpz_fib_ui):
		F(2k+1) = 4 F(k)^2 - F(k-1)^2 + 2 (-1)^k
		F(2k-1) = F(k)^2 + F(k-1)^2
		F(2k)   = F(2k+1) - F(2k-1)
	The state (F(k), F(k-1)) starts at k = 1 (the leading bit of n) and takes the other bits from the top:
	a 0 bit gives k' = 2k, (F(2k), F(2k-1)), a 1 bit k' = 2k+1, (F(2k+1), F(2k)).  Two products and two
	reductions per bit.
*/
static void mpz_fib_mod(mpz_t fn, const mpz_t n, const mpz_t m)
{
	mpz_t fk, fk1, s, s1;		// F(k), F(k-1), squares
	mpz_inits(fk, fk1, s, s1, NULL);
	mpz_set_ui(fk, 1);
	mpz_set_ui(fk1, 0);
	bool k_odd = true;		// k = 1

	for(size_t i = mpz_sizeinbase(n, 2) - 1; i-- > 0;)
	{
		mpz_mul(s, fk, fk);		// F(k)^2
		mpz_mul(s1, fk1, fk1);		// F(k-1)^2

		// fk = F(2k+1) = 4 F(k)^2 - F(k-1)^2 + 2(-1)^k
		mpz_mul_2exp(fk, s, 2);
		mpz_sub(fk, fk, s1);
		if(k_odd) mpz_sub_ui(fk, fk, 2); else mpz_add_ui(fk, fk, 2);
		mpz_mod(fk, fk, m);

		// fk1 = F(2k-1) = F(k)^2 + F(k-1)^2
		mpz_add(fk1, s, s1);
		mpz_mod(fk1, fk1, m);

		// s = F(2k) = F(2k+1) - F(2k-1)
		mpz_sub(s, fk, fk1);
		if(mpz_sgn(s) < 0) mpz_add(s, s, m);

		const bool bit = mpz_tstbit(n, (mp_bitcnt_t)i);
		if(bit) mpz_swap(fk1, s);	// (F(2k+1), F(2k))
		else mpz_swap(fk, s);		// (F(2k), F(2k-1))
		k_odd = bit;
	}

	mpz_set(fn, fk);
	mpz_clears(fk, fk1, s, s1, NULL);
}

/*
	Wall-Sun-Sun:  F(p - (5/p)) = p*R1 (mod p^2) for a prime p != 2, 5, and R1 = 0 for a Wall-Sun-Sun
	prime.  (5/p) = +1 if p = 1, 4 mod 5, -1 if p = 2, 3 mod 5.
*/
void gmp_wallsunsun_fibonacci128(__uint128_t p, wallsunsun_cpu_result_t *out, uint64_t threshold)
{
	mpz_t P, P2, E, X, R0, R1, t;
	mpz_inits(P, P2, E, X, R0, R1, t, NULL);

	mpz_set_u128(P, p);
	mpz_mul(P2, P, P);

	const uint32_t pmod5 = (uint32_t)(p % 5);
	if(pmod5 == 1U || pmod5 == 4U) mpz_sub_ui(E, P, 1);
	else if(pmod5 == 2U || pmod5 == 3U) mpz_add_ui(E, P, 1);
	else mpz_set(E, P);			// p = 5: (5/5) = 0

	mpz_fib_mod(X, E, P2);			// F_e mod p^2

	memset(out, 0, sizeof(*out));
	out->special = p_radix_quotient(X, P, threshold, &out->fibonacci_pass, &out->quot, &out->r1, R0, R1, t);

	mpz_clears(P, P2, E, X, R0, R1, t, NULL);
}
