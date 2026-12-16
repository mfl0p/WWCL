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
	wieferich.cl
	Bryan Little, Dec 2026

	test a 96 bit number with a combined Euler–Jacobi base-2 PRP test and Wieferich test

	2^((p-1)/2) mod p^2 in p-radix Montgomery form.  With jacobi = (2/p), Euler's criterion
	for a prime is 2^((p-1)/2) - jacobi = 0 (mod p), and then 2^((p-1)/2) = jacobi + p*R1 (mod p^2):
	R1 is the half-exponent Wieferich quotient, 0 for a Wieferich prime (the Fermat quotient
	(2^(p-1) - 1)/p is 2*jacobi*R1 mod p).  The PRPs go to the Wall-Sun-Sun kernel, with q, one and two.

*/

__kernel __attribute__ ((reqd_work_group_size(256, 1, 1))) void wieferich(const cl_uint96_t low, __global const uint *g_offset, __global result *g_result,
			__global uint *g_primecount, __global uint *g_cksum, __global ulong *g_total_pcnt, __global uint16 *g_prime,
			const uint psize)
{
	// the segment's candidates.  More than psize is an overflow (the host stops with an error at its next
	// batch wait with a counter read, or at its next checkpoint): only the psize offsets written are read, and so at most psize PRPs are
	// written to g_prime.
	const uint pcnt = min(g_primecount[0], psize);
	const uint lid = get_local_id(0);
	const uint ls = get_local_size(0);
	const uint group = get_group_id(0);
	const uint gid = get_global_id(0);

	if(group * ls >= pcnt) return;	// no work for any thread in group

	__local cl_uint96_t sum[256];
	__local uint lcount, gbase;	// the group's probable primes, and their first slot in g_prime
	sum[lid] = zero96();
	if(!lid) lcount = 0;
	barrier(CLK_LOCAL_MEM_FENCE);

	// this work-item's probable prime for the Wall-Sun-Sun kernel, written after the group's slots are known
	uint loff = 0xFFFFFFFFU;
	uint16 r_prime;

	if(gid < pcnt)
	{
		const uint offset = g_offset[gid];
		const cl_uint96_t p = add_u32_wrap(low, offset);
		const cl_uint96_t q = mont_inv_pos96(p);
		const m2p96_t one = m2p_one96(p);
		const m2p96_t two = m2p_dup96(one, p);
		const cl_uint96_t half_exponent = shr1_96(p);

		const uint pmod8 = p.lo & 7U;
		const int jacobi = ((pmod8 == 3U) || (pmod8 == 5U)) ? -1 : 1;

		// half_mont is montgomerized 2^((p - 1) / 2) mod p^2
		const m2p96_t half_mont = pow2_m2p96(half_exponent, two, p, q);

		// half_mj_mont is montgomerized 2^((p - 1) / 2) - jacobi mod p^2
		const m2p96_t half_mj_mont = (jacobi < 0) ? m2p_add96(half_mont, one, p) : m2p_sub96(half_mont, one, p);  

		/*
			Euler's criterion requires

				2^((p - 1) / 2) - jacobi = 0 mod p.
		*/
		const uint euler_pass = eq96( half_mj_mont.r0, zero96() );

		if(euler_pass)
		{
			// Convert the half-exponent quotient out of Montgomery form.
			const cl_uint96_t half_quotient = mont_get_modp96(half_mj_mont.r1, p, q);

			/*
				Store the smaller signed representative:

					+half_quotient
					-(p - half_quotient)

				Exact Wieferich prime:
					half_quotient == 0  -> special = 0
			*/
			const cl_uint96_t threshold = make96_from64(SPECIAL_THRESHOLD);
			const cl_uint96_t delta = sub96_wrap(p, half_quotient);
			const uint positive_pass = le96(half_quotient, threshold);
			const uint negative_pass = le96(delta, threshold);

			if(positive_pass || negative_pass)
			{
				long special;

				if(negative_pass && (!positive_pass || lt96(delta, half_quotient)))
					special = -small96_to_long(delta);
				else
					special = small96_to_long(half_quotient);

				store_result(p, jacobi, special, g_primecount, g_result);
			}

			sum[lid] = half_quotient;

			// Prime for the Wall-Sun-Sun test kernel: a slot in the group's part of g_prime
			loff = atomic_inc(&lcount);
			r_prime = make_uint16(offset, q, one, two);
		}
	}

	// one global atomic per work-group
	barrier(CLK_LOCAL_MEM_FENCE);
	if(!lid) gbase = lcount ? atomic_add(&g_primecount[3], lcount) : 0;
	barrier(CLK_LOCAL_MEM_FENCE);
	if(loff != 0xFFFFFFFFU) g_prime[gbase + loff] = r_prime;

	for(uint s = 128; s > 0; s >>= 1)
	{
		if(lid < s)
			sum[lid] = add96_wrap( sum[lid], sum[lid+s] );
		barrier(CLK_LOCAL_MEM_FENCE);
	}

	// add the group's checksum to the total
	if(!lid)
		atomic_add96(g_cksum, sum[0]);

	// add the segment's candidate count to the total, and keep the largest count of a segment since the
	// checkpoint (an overflow of the candidate array is reported by the host)
	if(!gid){
		g_total_pcnt[0] += pcnt;
		g_primecount[1] = max(g_primecount[1], g_primecount[0]);
	}
}
