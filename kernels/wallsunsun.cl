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
	wallsunsun.cl
	Bryan Little, Dec 2026

	test a 96 bit number with a Wall-Sun-Sun test

	F_{p-eps} mod p^2 (eps = (p/5)) from a Lucas ladder, one square and one multiply per bit.

	Lucas numbers V_k = L_k (P = 1, Q = -1), the pair (V_k, V_{k+1}) from k = 1:
		V_{2k}   = V_k^2     - 2 Q^k
		V_{2k+1} = V_k V_{k+1} - Q^k
		V_{2k+2} = V_{k+1}^2 + 2 Q^k		(Q^{k+1} = -Q^k)
	and at the end, n = p - eps:
		5 F_n = 2 V_{n+1} - V_n
	F_n mod p^2 is that times 5^-1 mod p^2.  Multiplying the Montgomery form of 5 F_n by the plain
	(not Montgomery) digits of 5^-1 gives the plain digits of F_n directly.  The ladder holds for any
	n >= 1, and 5^-1 mod p^2 exists for any p coprime to 5 (the candidates are odd and not multiples of 5).

	Self check: for a prime p, F_{p-eps} == 0 and L_{p-eps} == 2 eps (mod p).  If it fails, p is
	not prime or the GPU computed wrongly: a type 3 result for the CPU to check.

*/

// x / 5 for a 4-limb x (limbs[3] the top) that is a multiple of 5, as 96 bits (the quotient fits)
STATIC_INLINE cl_uint96_t div5_exact_128(const uint x0, const uint x1, const uint x2, const uint x3)
{
	ulong r = x3;
	r = ((r % 5) << 32) | x2;
	const uint q2 = (uint)(r / 5);
	r = ((r % 5) << 32) | x1;
	const uint q1 = (uint)(r / 5);
	r = ((r % 5) << 32) | x0;
	const uint q0 = (uint)(r / 5);
	return make96(q0, q1, q2);
}

/*
	5^-1 mod p^2 as plain p-radix digits c0 + p*c1 (p odd, not a multiple of 5):
	k in [1, 4] with k*p == -1 (mod 5), c0 = (k*p + 1)/5 = 5^-1 mod p, and 5*c0 = 1 + k*p,
	so c1 = -k*c0 mod p.
*/
STATIC_INLINE m2p96_t inv5_plain(const cl_uint96_t p, const uint pmod5)
{
	const uint k = (pmod5 == 1U) ? 4U : ((pmod5 == 2U) ? 2U : ((pmod5 == 3U) ? 3U : 1U));

	// k*p + 1, 4 limbs
	ulong t = (ulong)p.lo * k + 1UL;
	const uint x0 = (uint)t;
	t = (ulong)p.mid * k + (t >> 32);
	const uint x1 = (uint)t;
	t = (ulong)p.hi * k + (t >> 32);
	const uint x2 = (uint)t;
	const uint x3 = (uint)(t >> 32);

	const cl_uint96_t c0 = div5_exact_128(x0, x1, x2, x3);

	// k*c0 mod p with k <= 4 modular additions, then negate
	cl_uint96_t kc = c0;
	for(uint i = 1; i < k; ++i) kc = add_mod96(kc, c0, p);
	const cl_uint96_t c1 = is_zero96(kc) ? kc : sub96_wrap(p, kc);

	return make_m2p96(c0, c1);
}

__kernel __attribute__ ((reqd_work_group_size(256, 1, 1))) void wallsunsun(const cl_uint96_t low, __global result *g_result, __global uint *g_primecount,
			__global uint *g_cksum, __global ulong *g_total_pcnt, __global const uint16 *g_prime)
{
	const uint pcnt = g_primecount[3];
	const uint lid = get_local_id(0);
	const uint ls = get_local_size(0);
	const uint group = get_group_id(0);
	const uint gid = get_global_id(0);

	if(group * ls >= pcnt) return;	// no work for any thread in group

	__local cl_uint96_t sum[256];
	sum[lid] = zero96();

	if(gid < pcnt)
	{
		cl_uint96_t p, q;
		m2p96_t one, two;
		const uint16 r_prime = g_prime[gid]; 
		get_uint16( low, r_prime, &p, &q, &one, &two );

		const uint pMod5 = mod5_96(p);
		const int kro = (pMod5 == 2U || pMod5 == 3U) ? -1 : 1;

		// e = p - kro, so e = p + 1 when (p/5) = -1, and e = p - 1 when (p/5) = +1.  Below 2^96.
		const cl_uint96_t e = (kro < 0) ? add_u32_wrap(p, 1U) : sub96_wrap(p, make96(1U, 0U, 0U));
		int bit = msb_index96(e) - 1;

		// constants in Montgomery/p-radix form: -1 and -2 by subtraction from zero
		const m2p96_t zero = make_m2p96(zero96(), zero96());
		const m2p96_t neg_one = m2p_sub96(zero, one, p);
		const m2p96_t neg_two = m2p_sub96(zero, two, p);

		// (V_k, V_{k+1}) = (L_1, L_2) = (1, 3)
		m2p96_t vk = one;
		m2p96_t vk1 = m2p_add96(one, two, p);
		uint k_odd = 1U;		// Q^k = (-1)^k = -1

		while(bit >= 0)
		{
			const uint eb = bit_test96(e, bit);

			// V_{2k+1} = V_k V_{k+1} - Q^k
			m2p96_t cross = m2p_mul96(vk, vk1, p, q);
			cross = m2p_add96(cross, k_odd ? one : neg_one, p);

			// eb = 0: V_{2k} = V_k^2 - 2 Q^k,  eb = 1: V_{2k+2} = V_{k+1}^2 + 2 Q^k
			// -2 Q^k is +2 for k odd, +2 Q^k is +2 for k even
			m2p96_t sq = m2p_square96(eb ? vk1 : vk, p, q);
			sq = m2p_add96(sq, (eb ^ k_odd) ? two : neg_two, p);

			vk  = eb ? cross : sq;
			vk1 = eb ? sq : cross;
			k_odd = eb;		// 2k + eb
			bit--;
		}

		// 5 F_n = 2 V_{n+1} - V_n, then F_n = 5 F_n * 5^-1 in plain p-radix digits
		const m2p96_t five_f = m2p_sub96(m2p_dup96(vk1, p), vk, p);
		const m2p96_t a = m2p_mul96(five_f, inv5_plain(p, pMod5), p, q);

		/*
		   verify calculations: F_n == 0 and L_n == 2 kro (mod p).
		   2 kro in Montgomery form is two.r0 for kro = +1 and p - two.r0 for kro = -1.
		   If not, then p is not prime or there is a bug in this routine.
		*/
		const cl_uint96_t expected_v0 = (kro < 0) ? sub96_wrap(p, two.r0) : two.r0;
		const uint self_check = eq96(vk.r0, expected_v0) && is_zero96(a.r0);

		cl_uint96_t c21;

		if(self_check)
		{
			/*
			   a is F_n in plain p-radix digits and a.r0 == 0, so F_n = p*a.r1:
			   a.r1 is the Wall-Sun-Sun quotient F_n/p mod p.
			*/
			c21 = a.r1;

			/*
			    c21 is the Wall-Sun-Sun quotient mod p.

			    Store the smaller signed representative:

				+c21
				-(p - c21)

			    Exact Wall-Sun-Sun prime:
				c21 == 0  -> store 0
			*/
			const cl_uint96_t threshold = make96_from64(SPECIAL_THRESHOLD);
			const cl_uint96_t delta = sub96_wrap(p, c21);
			const uint positive_pass = le96(c21, threshold);
			const uint negative_pass = le96(delta, threshold);

			if(positive_pass || negative_pass)
			{
				long special;

				if(negative_pass && (!positive_pass || lt96(delta, c21)))
				{
					special = -small96_to_long(delta);
				}
				else
				{
					special = small96_to_long(c21);
				}

				store_result(p, 2, special, g_primecount, g_result);
			}
		}
		else
		{
			// a.r1 is the second p-radix digit of F_n mod p^2
			c21 = a.r1;

			// need to check primality on CPU to determine if there was an error
			store_result(p, 3, 0, g_primecount, g_result);			
		}

		// use c21 for the WallSunSun checksum
		sum[lid] = c21;
	}

	barrier(CLK_LOCAL_MEM_FENCE);

	for(uint s = 128; s > 0; s >>= 1)
	{
		if(lid < s)
			sum[lid] = add96_wrap( sum[lid], sum[lid+s] );
		barrier(CLK_LOCAL_MEM_FENCE);
	}

	// add the group's checksum to the total
	if(!lid)
		atomic_add96(g_cksum, sum[0]);

	// add prp count to total
	if(!gid)
		g_total_pcnt[1] += pcnt;
}

