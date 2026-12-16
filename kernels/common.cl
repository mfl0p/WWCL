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
	common.cl
	Bryan Little, Dec 2026

	shared kernel functions

*/

#ifndef NOASM
#define NOASM 0
#endif

#if defined(__NV_CL_C_VERSION) && !NOASM
	#define USE_NV_ASM 1
#else
	#define USE_NV_ASM 0
#endif

// Helper functions are static inline.  OpenCL C 1.1 has no static storage class (from OpenCL C 1.2), and
// a plain inline function there has C99 semantics (no definition is emitted for a call that is not
// inlined, so the program can fail to link): under OpenCL C 1.1 they are ordinary functions.
// __OPENCL_C_VERSION__ is defined by compilers for OpenCL 1.2 and later (also with -cl-std=CL1.1), an
// OpenCL 1.0/1.1 compiler defines only __OPENCL_VERSION__, and neither is defined when the kernels are
// compiled as C++ for a CPU test.
#if defined(__OPENCL_C_VERSION__)
	#if __OPENCL_C_VERSION__ < 120
		#define STATIC_INLINE
	#else
		#define STATIC_INLINE static inline
	#endif
#elif defined(__OPENCL_VERSION__)
	#define STATIC_INLINE
#else
	#define STATIC_INLINE static inline
#endif

typedef struct {
	long special;
	int type;
	uint lo;
	uint mid;
	uint hi;
} result;

typedef struct {
	uint lo;
	uint mid;
	uint hi;
} cl_uint96_t;

typedef struct {
	cl_uint96_t lo;
	cl_uint96_t hi;
} cl_uint192_t;

typedef struct {
	cl_uint96_t r0;
	cl_uint96_t r1;
} m2p96_t;

// size of the result array, set by the host (-DNUMRESULTS)
#ifndef NUMRESULTS
#define NUMRESULTS 1000000
#endif

// Results past the end of the array are not written, but still counted: the host stops with an
// overflow error at the next checkpoint.  It forces a checkpoint when the array is half full.
STATIC_INLINE void store_result(const cl_uint96_t p, const int type, const long special, __global uint *g_primecount, __global result *g_result){
	result res;
	res.special = special;
	res.type = type;
	res.lo = p.lo;
	res.mid = p.mid;
	res.hi = p.hi;
	const uint i = atomic_inc(&g_primecount[2]);
	if(i < NUMRESULTS) g_result[i] = res;
}

STATIC_INLINE cl_uint96_t make96(const uint lo, const uint mid, const uint hi)
{
	cl_uint96_t x = { lo, mid, hi };
	return x;
}

STATIC_INLINE cl_uint96_t make96_from64(const ulong x)
{
	return make96((uint)x, (uint)(x >> 32), 0U);
}

STATIC_INLINE m2p96_t make_m2p96(const cl_uint96_t r0, const cl_uint96_t r1)
{
	m2p96_t x = { r0, r1 };
	return x;
}

STATIC_INLINE cl_uint96_t zero96(void) { return make96(0U, 0U, 0U); }
STATIC_INLINE cl_uint96_t one96(void)  { return make96(1U, 0U, 0U); }

STATIC_INLINE uint is_zero96(const cl_uint96_t a)
{
	return (a.lo == 0U) && (a.mid == 0U) && (a.hi == 0U);
}

STATIC_INLINE uint eq96(const cl_uint96_t a, const cl_uint96_t b)
{
	return (a.lo == b.lo) && (a.mid == b.mid) && (a.hi == b.hi);
}

STATIC_INLINE uint lt96(const cl_uint96_t a, const cl_uint96_t b)
{
	return (a.hi < b.hi) || ((a.hi == b.hi) && ((a.mid < b.mid) || ((a.mid == b.mid) && (a.lo < b.lo))));
}

STATIC_INLINE uint ge96(const cl_uint96_t a, const cl_uint96_t b)
{
	return !lt96(a, b);
}

STATIC_INLINE uint le96(const cl_uint96_t a, const cl_uint96_t b)
{
	return !lt96(b, a);
}

/*
   For modulus 5, 2^32 == 1 (mod 5), so a 96-bit value
   lo + 2^32*mid + 2^64*hi is congruent to lo+mid+hi modulo 5.
*/
STATIC_INLINE uint mod5_96(const cl_uint96_t x)
{
	return ((x.lo % 5U) + (x.mid % 5U) + (x.hi % 5U)) % 5U;
}

STATIC_INLINE cl_uint96_t add96_carry(const cl_uint96_t a, const cl_uint96_t b, uint *carry)
{
	cl_uint96_t r;
	uint c;

#if USE_NV_ASM

	uint r0, r1, r2;

	asm volatile(
		"{\n\t"
		".reg .u32 aa0, aa1, aa2;\n\t"
		".reg .u32 bb0, bb1, bb2;\n\t"

		"mov.u32 aa0, %4;\n\t"
		"mov.u32 aa1, %5;\n\t"
		"mov.u32 aa2, %6;\n\t"
		"mov.u32 bb0, %7;\n\t"
		"mov.u32 bb1, %8;\n\t"
		"mov.u32 bb2, %9;\n\t"

		"add.cc.u32      %0, aa0, bb0;\n\t"
		"addc.cc.u32     %1, aa1, bb1;\n\t"
		"addc.cc.u32     %2, aa2, bb2;\n\t"
		"addc.u32        %3, 0, 0;\n\t"
		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(c)
		: "r"(a.lo), "r"(a.mid), "r"(a.hi),
		  "r"(b.lo), "r"(b.mid), "r"(b.hi)
	);

	r.lo = r0;
	r.mid = r1;
	r.hi = r2;

#else

	r.lo = a.lo + b.lo;
	const uint c0 = (r.lo < a.lo);

	const uint mid0 = a.mid + b.mid;
	const uint c1a = (mid0 < a.mid);
	r.mid = mid0 + c0;
	const uint c1b = (r.mid < mid0);
	const uint c1 = c1a | c1b;

	const uint hi0 = a.hi + b.hi;
	const uint c2a = (hi0 < a.hi);
	r.hi = hi0 + c1;
	const uint c2b = (r.hi < hi0);

	c = c2a | c2b;

#endif

	*carry = c;
	return r;
}

STATIC_INLINE cl_uint96_t add96_wrap(const cl_uint96_t a, const cl_uint96_t b)
{
	uint c;
	return add96_carry(a, b, &c);
}

STATIC_INLINE cl_uint96_t add_u32_carry(const cl_uint96_t a, const uint b, uint *carry)
{
	cl_uint96_t r;
	uint c;

#if USE_NV_ASM

	uint r0, r1, r2;

	asm volatile(
		"{\n\t"
		".reg .u32 aa0, aa1, aa2;\n\t"
		"mov.u32 aa0, %4;\n\t"
		"mov.u32 aa1, %5;\n\t"
		"mov.u32 aa2, %6;\n\t"
		"add.cc.u32      %0, aa0, %7;\n\t"
		"addc.cc.u32     %1, aa1, 0;\n\t"
		"addc.cc.u32     %2, aa2, 0;\n\t"
		"addc.u32        %3, 0, 0;\n\t"
		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(c)
		: "r"(a.lo), "r"(a.mid), "r"(a.hi), "r"(b)
	);

	r.lo = r0;
	r.mid = r1;
	r.hi = r2;

#else

	r.lo = a.lo + b;
	const uint c0 = (r.lo < a.lo);

	r.mid = a.mid + c0;
	const uint c1 = (r.mid < a.mid);

	r.hi = a.hi + c1;
	c = (r.hi < a.hi);

#endif

	*carry = c;
	return r;
}

STATIC_INLINE cl_uint96_t add_u32_wrap(const cl_uint96_t a, const uint b)
{
	uint c;
	return add_u32_carry(a, b, &c);
}

STATIC_INLINE cl_uint96_t sub96_borrow(const cl_uint96_t a, const cl_uint96_t b, uint *borrow)
{
	cl_uint96_t r;
	uint br;

#if USE_NV_ASM

	uint r0, r1, r2;

	asm volatile(
		"{\n\t"
		".reg .u32 aa0, aa1, aa2;\n\t"
		".reg .u32 bb0, bb1, bb2;\n\t"

		"mov.u32 aa0, %4;\n\t"
		"mov.u32 aa1, %5;\n\t"
		"mov.u32 aa2, %6;\n\t"
		"mov.u32 bb0, %7;\n\t"
		"mov.u32 bb1, %8;\n\t"
		"mov.u32 bb2, %9;\n\t"

		"sub.cc.u32      %0, aa0, bb0;\n\t"
		"subc.cc.u32     %1, aa1, bb1;\n\t"
		"subc.cc.u32     %2, aa2, bb2;\n\t"
		"subc.u32        %3, 0, 0;\n\t"
		"and.b32         %3, %3, 1;\n\t"
		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(br)
		: "r"(a.lo), "r"(a.mid), "r"(a.hi),
		  "r"(b.lo), "r"(b.mid), "r"(b.hi)
	);

	r.lo = r0;
	r.mid = r1;
	r.hi = r2;

#else

	const uint b0 = (a.lo < b.lo);
	r.lo = a.lo - b.lo;

	const uint mid0 = a.mid - b.mid;
	const uint b1a = (a.mid < b.mid);
	r.mid = mid0 - b0;
	const uint b1b = (mid0 < b0);
	const uint b1 = b1a | b1b;

	const uint hi0 = a.hi - b.hi;
	const uint b2a = (a.hi < b.hi);
	r.hi = hi0 - b1;
	const uint b2b = (hi0 < b1);

	br = b2a | b2b;

#endif

	*borrow = br;
	return r;
}

STATIC_INLINE cl_uint96_t sub96_wrap(const cl_uint96_t a, const cl_uint96_t b)
{
	uint borrow;
	return sub96_borrow(a, b, &borrow);
}

/* r = x + y (mod p), where 0 <= x,y < p */
STATIC_INLINE cl_uint96_t add_mod96(const cl_uint96_t x, const cl_uint96_t y, const cl_uint96_t p)
{
	const cl_uint96_t pmy = sub96_wrap(p, y);
	const uint reduce = ge96(x, pmy);
	cl_uint96_t r = add96_wrap(x, y);
	if (reduce) r = sub96_wrap(r, p);
	return r;
}

/* r = x + y (mod p), carry is the p-radix carry from x+y */
STATIC_INLINE cl_uint96_t add_mod_c96(const cl_uint96_t x, const cl_uint96_t y, const cl_uint96_t p, uint *carry)
{
	const cl_uint96_t pmy = sub96_wrap(p, y);
	const uint reduce = ge96(x, pmy);
	cl_uint96_t r = add96_wrap(x, y);
	if (reduce) r = sub96_wrap(r, p);
	*carry = reduce;
	return r;
}

/* Requires 0 <= x < p and y < p. */
STATIC_INLINE cl_uint96_t add_u32_mod96(const cl_uint96_t x, const uint y, const cl_uint96_t p)
{
	uint carry;
	cl_uint96_t r = add_u32_carry(x, y, &carry);
	if(carry || ge96(r, p))	r = sub96_wrap(r, p);
	return r;
}

/* r = x - y (mod p), where 0 <= x,y < p */
STATIC_INLINE cl_uint96_t sub_mod96(const cl_uint96_t x, const cl_uint96_t y, const cl_uint96_t p)
{
	uint borrow;
	cl_uint96_t r = sub96_borrow(x, y, &borrow);
	if (borrow) r = add96_wrap(r, p);
	return r;
}

/* r = x - y (mod p), borrow is the p-radix borrow from x-y */
STATIC_INLINE cl_uint96_t sub_mod_c96(const cl_uint96_t x, const cl_uint96_t y, const cl_uint96_t p, uint *carry)
{
	uint borrow;
	cl_uint96_t r = sub96_borrow(x, y, &borrow);
	if (borrow) r = add96_wrap(r, p);
	*carry = borrow;
	return r;
}

/* Allows y == p.  Since y == p is zero modulo p, x - y == x. */
STATIC_INLINE cl_uint96_t sub_mod96_y_le_p(const cl_uint96_t x, const cl_uint96_t y, const cl_uint96_t p)
{
	if (eq96(y, p)) return x;
	return sub_mod96(x, y, p);
}

/* x + y without reduction, for a result that may be exactly p (x < p, x + y <= p) */
STATIC_INLINE cl_uint96_t add_u32_allow_p(const cl_uint96_t x, const uint y)
{
	return add_u32_wrap(x, y);
}

/* r0 + p*r1 = (x0 + p*x1) + (y0 + p*y1) mod p^2 */
STATIC_INLINE m2p96_t m2p_add96(const m2p96_t x, const m2p96_t y, const cl_uint96_t p)
{
	m2p96_t r;

#if USE_NV_ASM

	uint r00, r01, r02;
	uint r10, r11, r12;

	asm volatile(
		"{\n\t"
		".reg .u32 x00, x01, x02, x10, x11, x12;\n\t"
		".reg .u32 y00, y01, y02, y10, y11, y12;\n\t"
		".reg .u32 pp0, pp1, pp2;\n\t"
		".reg .u32 c0, c1;\n\t"
		".reg .pred red0, red1, carry0, carry1;\n\t"
		".reg .pred gt_hi, eq_hi, gt_mid, eq_mid, ge_lo, tmp;\n\t"

		"mov.u32 x00, %6;\n\t"
		"mov.u32 x01, %7;\n\t"
		"mov.u32 x02, %8;\n\t"
		"mov.u32 x10, %9;\n\t"
		"mov.u32 x11, %10;\n\t"
		"mov.u32 x12, %11;\n\t"
		"mov.u32 y00, %12;\n\t"
		"mov.u32 y01, %13;\n\t"
		"mov.u32 y02, %14;\n\t"
		"mov.u32 y10, %15;\n\t"
		"mov.u32 y11, %16;\n\t"
		"mov.u32 y12, %17;\n\t"
		"mov.u32 pp0, %18;\n\t"
		"mov.u32 pp1, %19;\n\t"
		"mov.u32 pp2, %20;\n\t"

		/* r0 = x.r0 + y.r0 (mod p), with red0 as the base-p carry. */
		"add.cc.u32      %0, x00, y00;\n\t"
		"addc.cc.u32     %1, x01, y01;\n\t"
		"addc.cc.u32     %2, x02, y02;\n\t"
		"addc.u32        c0, 0, 0;\n\t"

		/* red0 = carry96 || r0 >= p. */
		"setp.gt.u32     gt_hi,  %2, pp2;\n\t"
		"setp.eq.u32     eq_hi,  %2, pp2;\n\t"
		"setp.gt.u32     gt_mid, %1, pp1;\n\t"
		"setp.eq.u32     eq_mid, %1, pp1;\n\t"
		"setp.ge.u32     ge_lo,  %0, pp0;\n\t"
		"and.pred        tmp, eq_mid, ge_lo;\n\t"
		"or.pred         tmp, gt_mid, tmp;\n\t"
		"and.pred        tmp, eq_hi, tmp;\n\t"
		"or.pred         red0, gt_hi, tmp;\n\t"
		"setp.ne.u32     carry0, c0, 0;\n\t"
		"or.pred         red0, red0, carry0;\n\t"

		/* If red0, subtract p once. */
		"@red0 sub.cc.u32  %0, %0, pp0;\n\t"
		"@red0 subc.cc.u32 %1, %1, pp1;\n\t"
		"@red0 subc.u32    %2, %2, pp2;\n\t"

		/* r1 = x.r1 + y.r1 + red0 (mod p). */
		"selp.u32        c1, 1, 0, red0;\n\t"
		"add.cc.u32      %3, x10, y10;\n\t"
		"addc.cc.u32     %4, x11, y11;\n\t"
		"addc.cc.u32     %5, x12, y12;\n\t"
		"addc.u32        c0, 0, 0;\n\t"
		"add.cc.u32      %3, %3, c1;\n\t"
		"addc.cc.u32     %4, %4, 0;\n\t"
		"addc.cc.u32     %5, %5, 0;\n\t"
		"addc.u32        c0, c0, 0;\n\t"

		/* red1 = carry96 || r1 >= p. */
		"setp.gt.u32     gt_hi,  %5, pp2;\n\t"
		"setp.eq.u32     eq_hi,  %5, pp2;\n\t"
		"setp.gt.u32     gt_mid, %4, pp1;\n\t"
		"setp.eq.u32     eq_mid, %4, pp1;\n\t"
		"setp.ge.u32     ge_lo,  %3, pp0;\n\t"
		"and.pred        tmp, eq_mid, ge_lo;\n\t"
		"or.pred         tmp, gt_mid, tmp;\n\t"
		"and.pred        tmp, eq_hi, tmp;\n\t"
		"or.pred         red1, gt_hi, tmp;\n\t"
		"setp.ne.u32     carry1, c0, 0;\n\t"
		"or.pred         red1, red1, carry1;\n\t"

		/* If red1, subtract p once. */
		"@red1 sub.cc.u32  %3, %3, pp0;\n\t"
		"@red1 subc.cc.u32 %4, %4, pp1;\n\t"
		"@red1 subc.u32    %5, %5, pp2;\n\t"
		"}\n\t"
		: "=r"(r00), "=r"(r01), "=r"(r02),
		  "=r"(r10), "=r"(r11), "=r"(r12)
		: "r"(x.r0.lo), "r"(x.r0.mid), "r"(x.r0.hi),
		  "r"(x.r1.lo), "r"(x.r1.mid), "r"(x.r1.hi),
		  "r"(y.r0.lo), "r"(y.r0.mid), "r"(y.r0.hi),
		  "r"(y.r1.lo), "r"(y.r1.mid), "r"(y.r1.hi),
		  "r"(p.lo), "r"(p.mid), "r"(p.hi)
	);

	r.r0 = make96(r00, r01, r02);
	r.r1 = make96(r10, r11, r12);

#else

	uint c;

	r.r0 = add_mod_c96(x.r0, y.r0, p, &c);
	r.r1 = add_mod96(x.r1, y.r1, p);
	if (c) r.r1 = add_u32_mod96(r.r1, 1U, p);

#endif

	return r;
}

/* r0 + p*r1 = (x0 + p*x1) - (y0 + p*y1) mod p^2 */
STATIC_INLINE m2p96_t m2p_sub96(const m2p96_t x, const m2p96_t y, const cl_uint96_t p)
{
	m2p96_t r;

#if USE_NV_ASM

	uint r00, r01, r02;
	uint r10, r11, r12;

	asm volatile(
		"{\n\t"
		".reg .u32 x00, x01, x02, x10, x11, x12;\n\t"
		".reg .u32 y00, y01, y02, y10, y11, y12;\n\t"
		".reg .u32 pp0, pp1, pp2;\n\t"
		".reg .u32 b0, b1, b2, c0;\n\t"
		".reg .pred borrow0, borrow1;\n\t"

		"mov.u32 x00, %6;\n\t"
		"mov.u32 x01, %7;\n\t"
		"mov.u32 x02, %8;\n\t"
		"mov.u32 x10, %9;\n\t"
		"mov.u32 x11, %10;\n\t"
		"mov.u32 x12, %11;\n\t"
		"mov.u32 y00, %12;\n\t"
		"mov.u32 y01, %13;\n\t"
		"mov.u32 y02, %14;\n\t"
		"mov.u32 y10, %15;\n\t"
		"mov.u32 y11, %16;\n\t"
		"mov.u32 y12, %17;\n\t"
		"mov.u32 pp0, %18;\n\t"
		"mov.u32 pp1, %19;\n\t"
		"mov.u32 pp2, %20;\n\t"

		/* r0 = x.r0 - y.r0 (mod p), with borrow0 as the base-p borrow. */
		"sub.cc.u32      %0, x00, y00;\n\t"
		"subc.cc.u32     %1, x01, y01;\n\t"
		"subc.cc.u32     %2, x02, y02;\n\t"
		"subc.u32        b0, 0, 0;\n\t"
		"and.b32         b0, b0, 1;\n\t"
		"setp.ne.u32     borrow0, b0, 0;\n\t"

		/* If x.r0 < y.r0, add p to the wrapped difference. */
		"@borrow0 add.cc.u32  %0, %0, pp0;\n\t"
		"@borrow0 addc.cc.u32 %1, %1, pp1;\n\t"
		"@borrow0 addc.u32    %2, %2, pp2;\n\t"

		/* r1 = x.r1 - y.r1 - borrow0 (mod p). */
		"sub.cc.u32      %3, x10, y10;\n\t"
		"subc.cc.u32     %4, x11, y11;\n\t"
		"subc.cc.u32     %5, x12, y12;\n\t"
		"subc.u32        b1, 0, 0;\n\t"
		"and.b32         b1, b1, 1;\n\t"
		"selp.u32        c0, 1, 0, borrow0;\n\t"
		"sub.cc.u32      %3, %3, c0;\n\t"
		"subc.cc.u32     %4, %4, 0;\n\t"
		"subc.cc.u32     %5, %5, 0;\n\t"
		"subc.u32        b2, 0, 0;\n\t"
		"and.b32         b2, b2, 1;\n\t"
		"or.b32          b1, b1, b2;\n\t"
		"setp.ne.u32     borrow1, b1, 0;\n\t"

		/* If the r1 subtraction borrowed, add p once. */
		"@borrow1 add.cc.u32  %3, %3, pp0;\n\t"
		"@borrow1 addc.cc.u32 %4, %4, pp1;\n\t"
		"@borrow1 addc.u32    %5, %5, pp2;\n\t"
		"}\n\t"
		: "=r"(r00), "=r"(r01), "=r"(r02),
		  "=r"(r10), "=r"(r11), "=r"(r12)
		: "r"(x.r0.lo), "r"(x.r0.mid), "r"(x.r0.hi),
		  "r"(x.r1.lo), "r"(x.r1.mid), "r"(x.r1.hi),
		  "r"(y.r0.lo), "r"(y.r0.mid), "r"(y.r0.hi),
		  "r"(y.r1.lo), "r"(y.r1.mid), "r"(y.r1.hi),
		  "r"(p.lo), "r"(p.mid), "r"(p.hi)
	);

	r.r0 = make96(r00, r01, r02);
	r.r1 = make96(r10, r11, r12);

#else

	uint borrow;

	r.r0 = sub_mod_c96(x.r0, y.r0, p, &borrow);
	r.r1 = sub_mod96(x.r1, y.r1, p);
	if(borrow) r.r1 = sub_mod96(r.r1, one96(), p);

#endif

	return r;
}

STATIC_INLINE cl_uint192_t add192_carry(const cl_uint192_t a, const cl_uint192_t b, uint *carry)
{
	cl_uint192_t r;
	uint c;

#if USE_NV_ASM

	uint r0, r1, r2, r3, r4, r5;

	asm volatile(
		"{\n\t"
		".reg .u32 aa0, aa1, aa2, aa3, aa4, aa5;\n\t"
		".reg .u32 bb0, bb1, bb2, bb3, bb4, bb5;\n\t"

		"mov.u32 aa0, %7;\n\t"
		"mov.u32 aa1, %8;\n\t"
		"mov.u32 aa2, %9;\n\t"
		"mov.u32 aa3, %10;\n\t"
		"mov.u32 aa4, %11;\n\t"
		"mov.u32 aa5, %12;\n\t"
		"mov.u32 bb0, %13;\n\t"
		"mov.u32 bb1, %14;\n\t"
		"mov.u32 bb2, %15;\n\t"
		"mov.u32 bb3, %16;\n\t"
		"mov.u32 bb4, %17;\n\t"
		"mov.u32 bb5, %18;\n\t"

		"add.cc.u32      %0, aa0, bb0;\n\t"
		"addc.cc.u32     %1, aa1, bb1;\n\t"
		"addc.cc.u32     %2, aa2, bb2;\n\t"
		"addc.cc.u32     %3, aa3, bb3;\n\t"
		"addc.cc.u32     %4, aa4, bb4;\n\t"
		"addc.cc.u32     %5, aa5, bb5;\n\t"
		"addc.u32        %6, 0, 0;\n\t"
		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2),
		  "=r"(r3), "=r"(r4), "=r"(r5), "=r"(c)
		: "r"(a.lo.lo), "r"(a.lo.mid), "r"(a.lo.hi),
		  "r"(a.hi.lo), "r"(a.hi.mid), "r"(a.hi.hi),
		  "r"(b.lo.lo), "r"(b.lo.mid), "r"(b.lo.hi),
		  "r"(b.hi.lo), "r"(b.hi.mid), "r"(b.hi.hi)
	);

	r.lo.lo = r0;
	r.lo.mid = r1;
	r.lo.hi = r2;
	r.hi.lo = r3;
	r.hi.mid = r4;
	r.hi.hi = r5;

#else

	uint c0, c1, c2;

	r.lo = add96_carry(a.lo, b.lo, &c0);
	r.hi = add96_carry(a.hi, b.hi, &c1);

	if (c0)
		r.hi = add96_carry(r.hi, one96(), &c2);
	else
		c2 = 0U;

	c = c1 | c2;

#endif

	*carry = c;
	return r;
}

STATIC_INLINE cl_uint192_t add192_wrap(const cl_uint192_t a, const cl_uint192_t b)
{
	uint c;
	return add192_carry(a, b, &c);
}

STATIC_INLINE cl_uint192_t wide_from_low96(const cl_uint96_t lo)
{
	cl_uint192_t r;
	r.lo = lo;
	r.hi = zero96();
	return r;
}

STATIC_INLINE cl_uint96_t mul_lo96(const cl_uint96_t a, const cl_uint96_t b)
{
	const uint a0 = a.lo;
	const uint a1 = a.mid;
	const uint a2 = a.hi;

	const uint b0 = b.lo;
	const uint b1 = b.mid;
	const uint b2 = b.hi;

	uint r0, r1, r2;

#if USE_NV_ASM

	asm volatile(
		"{\n\t"
		".reg .u32 aa0, aa1, aa2;\n\t"
		".reg .u32 bb0, bb1, bb2;\n\t"

		"mov.u32 aa0, %3;\n\t"
		"mov.u32 aa1, %4;\n\t"
		"mov.u32 aa2, %5;\n\t"
		"mov.u32 bb0, %6;\n\t"
		"mov.u32 bb1, %7;\n\t"
		"mov.u32 bb2, %8;\n\t"

		/*
			Column 0:
				r0 = low(a0*b0)
				r1 = high(a0*b0)
		*/
		"mul.lo.u32       %0, aa0, bb0;\n\t"
		"mul.hi.u32       %1, aa0, bb0;\n\t"

		/*
			Column 1:
				r1 += low(a0*b1)
				r2  = high(a0*b1) + carry

				r1 += low(a1*b0)
				r2 += high(a1*b0) + carry

			Carry out of r2 is word 3, which is discarded for low96.
		*/
		"mad.lo.cc.u32    %1, aa0, bb1, %1;\n\t"
		"madc.hi.u32      %2, aa0, bb1, 0;\n\t"

		"mad.lo.cc.u32    %1, aa1, bb0, %1;\n\t"
		"madc.hi.u32      %2, aa1, bb0, %2;\n\t"

		/*
			Column 2:
				Only low 32 bits of these products affect r2.
				Carries out of r2 are discarded mod 2^96.
		*/
		"mad.lo.u32       %2, aa0, bb2, %2;\n\t"
		"mad.lo.u32       %2, aa1, bb1, %2;\n\t"
		"mad.lo.u32       %2, aa2, bb0, %2;\n\t"

		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2)
		: "r"(a0), "r"(a1), "r"(a2),
		  "r"(b0), "r"(b1), "r"(b2)
	);

#else

	ulong carry;
	ulong sum_lo;
	ulong sum_hi;

#define ADD_PROD_32(x_, y_)                    \
	do {                                       \
		const uint _x = (x_);                  \
		const uint _y = (y_);                  \
		sum_lo += (ulong)(_x * _y);            \
		sum_hi += (ulong)mul_hi(_x, _y);       \
	} while (0)

#define ADD_PROD_LO32(x_, y_)                  \
	do {                                       \
		const uint _x = (x_);                  \
		const uint _y = (y_);                  \
		sum_lo += (ulong)(_x * _y);            \
	} while (0)

	// Column 0
	carry = 0;
	sum_lo = carry & 0xffffffffUL;
	sum_hi = carry >> 32;
	ADD_PROD_32(a0, b0);
	r0 = (uint)sum_lo;
	carry = sum_hi + (sum_lo >> 32);

	// Column 1
	sum_lo = carry & 0xffffffffUL;
	sum_hi = carry >> 32;
	ADD_PROD_32(a0, b1);
	ADD_PROD_32(a1, b0);
	r1 = (uint)sum_lo;
	carry = sum_hi + (sum_lo >> 32);

	// Column 2, low half only
	sum_lo = carry & 0xffffffffUL;
	ADD_PROD_LO32(a0, b2);
	ADD_PROD_LO32(a1, b1);
	ADD_PROD_LO32(a2, b0);
	r2 = (uint)sum_lo;

#undef ADD_PROD_LO32
#undef ADD_PROD_32

#endif

	cl_uint96_t r;
	r.lo = r0;
	r.mid = r1;
	r.hi = r2;
	return r;
}

STATIC_INLINE cl_uint192_t mul_wide96(const cl_uint96_t a, const cl_uint96_t b)
{
	const uint a0 = a.lo;
	const uint a1 = a.mid;
	const uint a2 = a.hi;

	const uint b0 = b.lo;
	const uint b1 = b.mid;
	const uint b2 = b.hi;

	uint r0, r1, r2, r3, r4, r5;

#if USE_NV_ASM

	asm volatile(
		"{\n\t"
		".reg .u32 aa0, aa1, aa2;\n\t"
		".reg .u32 bb0, bb1, bb2;\n\t"
		".reg .u32 c0, c1;\n\t"

		"mov.u32 aa0, %6;\n\t"
		"mov.u32 aa1, %7;\n\t"
		"mov.u32 aa2, %8;\n\t"
		"mov.u32 bb0, %9;\n\t"
		"mov.u32 bb1, %10;\n\t"
		"mov.u32 bb2, %11;\n\t"

		/*
			Column 0:
				total = a0*b0
				r0 = low32(total)
				carry = total >> 32
		*/
		"mul.lo.u32       %0, aa0, bb0;\n\t"
		"mul.hi.u32       c0, aa0, bb0;\n\t"
		"mov.u32          c1, 0;\n\t"

		/*
			Column 1:
				total = carry + a0*b1 + a1*b0
		*/
		"mov.u32          %1, c0;\n\t"
		"mov.u32          c0, c1;\n\t"
		"mov.u32          c1, 0;\n\t"

		"mad.lo.cc.u32    %1, aa0, bb1, %1;\n\t"
		"madc.hi.cc.u32   c0, aa0, bb1, c0;\n\t"
		"addc.u32         c1, c1, 0;\n\t"

		"mad.lo.cc.u32    %1, aa1, bb0, %1;\n\t"
		"madc.hi.cc.u32   c0, aa1, bb0, c0;\n\t"
		"addc.u32         c1, c1, 0;\n\t"

		/*
			Column 2:
				total = carry + a0*b2 + a1*b1 + a2*b0
		*/
		"mov.u32          %2, c0;\n\t"
		"mov.u32          c0, c1;\n\t"
		"mov.u32          c1, 0;\n\t"

		"mad.lo.cc.u32    %2, aa0, bb2, %2;\n\t"
		"madc.hi.cc.u32   c0, aa0, bb2, c0;\n\t"
		"addc.u32         c1, c1, 0;\n\t"

		"mad.lo.cc.u32    %2, aa1, bb1, %2;\n\t"
		"madc.hi.cc.u32   c0, aa1, bb1, c0;\n\t"
		"addc.u32         c1, c1, 0;\n\t"

		"mad.lo.cc.u32    %2, aa2, bb0, %2;\n\t"
		"madc.hi.cc.u32   c0, aa2, bb0, c0;\n\t"
		"addc.u32         c1, c1, 0;\n\t"

		/*
			Column 3:
				total = carry + a1*b2 + a2*b1
		*/
		"mov.u32          %3, c0;\n\t"
		"mov.u32          c0, c1;\n\t"
		"mov.u32          c1, 0;\n\t"

		"mad.lo.cc.u32    %3, aa1, bb2, %3;\n\t"
		"madc.hi.cc.u32   c0, aa1, bb2, c0;\n\t"
		"addc.u32         c1, c1, 0;\n\t"

		"mad.lo.cc.u32    %3, aa2, bb1, %3;\n\t"
		"madc.hi.cc.u32   c0, aa2, bb1, c0;\n\t"
		"addc.u32         c1, c1, 0;\n\t"

		/*
			Column 4:
				total = carry + a2*b2
		*/
		"mov.u32          %4, c0;\n\t"
		"mov.u32          c0, c1;\n\t"
		"mov.u32          c1, 0;\n\t"

		"mad.lo.cc.u32    %4, aa2, bb2, %4;\n\t"
		"madc.hi.cc.u32   c0, aa2, bb2, c0;\n\t"
		"addc.u32         c1, c1, 0;\n\t"

		/*
			Column 5:
				final carry.
			For a true 96x96 product, c1 must be zero here.
		*/
		"mov.u32          %5, c0;\n\t"

		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2),
		  "=r"(r3), "=r"(r4), "=r"(r5)
		: "r"(a0), "r"(a1), "r"(a2),
		  "r"(b0), "r"(b1), "r"(b2)
	);

#else

	ulong carry;
	ulong sum_lo;
	ulong sum_hi;

#define ADD_PROD_32(x_, y_)                    \
	do {                                       \
		const uint _x = (x_);                  \
		const uint _y = (y_);                  \
		sum_lo += (ulong)(_x * _y);            \
		sum_hi += (ulong)mul_hi(_x, _y);       \
	} while (0)

	carry = 0;

	// Column 0
	sum_lo = carry & 0xffffffffUL;
	sum_hi = carry >> 32;
	ADD_PROD_32(a0, b0);
	r0 = (uint)sum_lo;
	carry = sum_hi + (sum_lo >> 32);

	// Column 1
	sum_lo = carry & 0xffffffffUL;
	sum_hi = carry >> 32;
	ADD_PROD_32(a0, b1);
	ADD_PROD_32(a1, b0);
	r1 = (uint)sum_lo;
	carry = sum_hi + (sum_lo >> 32);

	// Column 2
	sum_lo = carry & 0xffffffffUL;
	sum_hi = carry >> 32;
	ADD_PROD_32(a0, b2);
	ADD_PROD_32(a1, b1);
	ADD_PROD_32(a2, b0);
	r2 = (uint)sum_lo;
	carry = sum_hi + (sum_lo >> 32);

	// Column 3
	sum_lo = carry & 0xffffffffUL;
	sum_hi = carry >> 32;
	ADD_PROD_32(a1, b2);
	ADD_PROD_32(a2, b1);
	r3 = (uint)sum_lo;
	carry = sum_hi + (sum_lo >> 32);

	// Column 4
	sum_lo = carry & 0xffffffffUL;
	sum_hi = carry >> 32;
	ADD_PROD_32(a2, b2);
	r4 = (uint)sum_lo;
	carry = sum_hi + (sum_lo >> 32);

	// Column 5
	r5 = (uint)carry;

#undef ADD_PROD_32

#endif

	cl_uint192_t r;

	r.lo.lo = r0;
	r.lo.mid = r1;
	r.lo.hi = r2;

	r.hi.lo = r3;
	r.hi.mid = r4;
	r.hi.hi = r5;

	return r;
}

/*
	a^2 for a 96-bit a, 192 bits: 6 32x32 products instead of mul_wide96's 9.  The three cross products
	a0*a1, a0*a2, a1*a2 are summed once and doubled (a shift of one bit), then the three squares a0^2,
	a1^2, a2^2 are added in at words 0..1, 2..3 and 4..5.
*/
STATIC_INLINE cl_uint192_t sqr_wide96(const cl_uint96_t a)
{
	const uint a0 = a.lo;
	const uint a1 = a.mid;
	const uint a2 = a.hi;

	uint r0, r1, r2, r3, r4, r5;

#if USE_NV_ASM

	asm volatile(
		"{\n\t"
		".reg .u32 aa0, aa1, aa2;\n\t"

		"mov.u32 aa0, %6;\n\t"
		"mov.u32 aa1, %7;\n\t"
		"mov.u32 aa2, %8;\n\t"

		/* cross products at words 1..4: a0*a1 at 1, a0*a2 at 2, a1*a2 at 3 */
		"mul.lo.u32       %1, aa0, aa1;\n\t"
		"mul.hi.u32       %2, aa0, aa1;\n\t"
		"mad.lo.cc.u32    %2, aa0, aa2, %2;\n\t"
		"madc.hi.u32      %3, aa0, aa2, 0;\n\t"
		"mad.lo.cc.u32    %3, aa1, aa2, %3;\n\t"
		"madc.hi.u32      %4, aa1, aa2, 0;\n\t"

		/* times 2, the top bit into word 5 */
		"add.cc.u32       %1, %1, %1;\n\t"
		"addc.cc.u32      %2, %2, %2;\n\t"
		"addc.cc.u32      %3, %3, %3;\n\t"
		"addc.cc.u32      %4, %4, %4;\n\t"
		"addc.u32         %5, 0, 0;\n\t"

		/* plus the squares: a0^2 at words 0..1, a1^2 at 2..3, a2^2 at 4..5 */
		"mul.lo.u32       %0, aa0, aa0;\n\t"
		"mad.hi.cc.u32    %1, aa0, aa0, %1;\n\t"
		"madc.lo.cc.u32   %2, aa1, aa1, %2;\n\t"
		"madc.hi.cc.u32   %3, aa1, aa1, %3;\n\t"
		"madc.lo.cc.u32   %4, aa2, aa2, %4;\n\t"
		"madc.hi.u32      %5, aa2, aa2, %5;\n\t"

		"}\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2),
		  "=r"(r3), "=r"(r4), "=r"(r5)
		: "r"(a0), "r"(a1), "r"(a2)
	);

#else

	// cross products at words 1..4 (their sum is below 2^160)
	const ulong c01 = (ulong)a0 * a1;
	const ulong c02 = (ulong)a0 * a2;
	const ulong c12 = (ulong)a1 * a2;
	ulong t;
	uint w1, w2, w3, w4, w5;
	w1 = (uint)c01;
	t = (c01 >> 32) + (ulong)(uint)c02;
	w2 = (uint)t;
	t = (t >> 32) + (c02 >> 32) + (ulong)(uint)c12;
	w3 = (uint)t;
	t = (t >> 32) + (c12 >> 32);
	w4 = (uint)t;

	// times 2
	w5 = w4 >> 31;
	w4 = (w4 << 1) | (w3 >> 31);
	w3 = (w3 << 1) | (w2 >> 31);
	w2 = (w2 << 1) | (w1 >> 31);
	w1 <<= 1;

	// plus the squares
	const ulong s0 = (ulong)a0 * a0;
	const ulong s1 = (ulong)a1 * a1;
	const ulong s2 = (ulong)a2 * a2;
	r0 = (uint)s0;
	t = (s0 >> 32) + w1;
	r1 = (uint)t;
	t = (t >> 32) + w2 + (ulong)(uint)s1;
	r2 = (uint)t;
	t = (t >> 32) + w3 + (s1 >> 32);
	r3 = (uint)t;
	t = (t >> 32) + w4 + (ulong)(uint)s2;
	r4 = (uint)t;
	t = (t >> 32) + w5 + (s2 >> 32);
	r5 = (uint)t;

#endif

	cl_uint192_t r;

	r.lo.lo = r0;
	r.lo.mid = r1;
	r.lo.hi = r2;

	r.hi.lo = r3;
	r.hi.mid = r4;
	r.hi.hi = r5;

	return r;
}

/*
	r0 + p*r1 = 2 * (x0 + p*x1) mod p^2, with 0 <= r0,r1 < p.
*/
STATIC_INLINE m2p96_t m2p_dup96(const m2p96_t x, const cl_uint96_t p)
{
	m2p96_t r;

#if USE_NV_ASM

	uint r00, r01, r02;
	uint r10, r11, r12;

	asm volatile(
		"{\n\t"
		".reg .u32 x00, x01, x02;\n\t"
		".reg .u32 x10, x11, x12;\n\t"
		".reg .u32 pp0, pp1, pp2;\n\t"
		".reg .u32 c0, c1;\n\t"
		".reg .pred red0, red1, carry0, carry1;\n\t"
		".reg .pred gt_hi, eq_hi, gt_mid, eq_mid, ge_lo, tmp;\n\t"

		"mov.u32 x00, %6;\n\t"
		"mov.u32 x01, %7;\n\t"
		"mov.u32 x02, %8;\n\t"
		"mov.u32 x10, %9;\n\t"
		"mov.u32 x11, %10;\n\t"
		"mov.u32 x12, %11;\n\t"
		"mov.u32 pp0, %12;\n\t"
		"mov.u32 pp1, %13;\n\t"
		"mov.u32 pp2, %14;\n\t"

		/* r0 = 2*x.r0. */
		"add.cc.u32      %0, x00, x00;\n\t"
		"addc.cc.u32     %1, x01, x01;\n\t"
		"addc.cc.u32     %2, x02, x02;\n\t"
		"addc.u32        c0, 0, 0;\n\t"

		/* red0 = carry96 || r0 >= p.  This is the base-p carry into r1. */
		"setp.gt.u32     gt_hi,  %2, pp2;\n\t"
		"setp.eq.u32     eq_hi,  %2, pp2;\n\t"
		"setp.gt.u32     gt_mid, %1, pp1;\n\t"
		"setp.eq.u32     eq_mid, %1, pp1;\n\t"
		"setp.ge.u32     ge_lo,  %0, pp0;\n\t"
		"and.pred        tmp, eq_mid, ge_lo;\n\t"
		"or.pred         tmp, gt_mid, tmp;\n\t"
		"and.pred        tmp, eq_hi, tmp;\n\t"
		"or.pred         red0, gt_hi, tmp;\n\t"
		"setp.ne.u32     carry0, c0, 0;\n\t"
		"or.pred         red0, red0, carry0;\n\t"

		/* If red0, subtract p once. */
		"@red0 sub.cc.u32  %0, %0, pp0;\n\t"
		"@red0 subc.cc.u32 %1, %1, pp1;\n\t"
		"@red0 subc.u32    %2, %2, pp2;\n\t"

		/* r1 = 2*x.r1 + red0. */
		"selp.u32        c1, 1, 0, red0;\n\t"
		"add.cc.u32      %3, x10, x10;\n\t"
		"addc.cc.u32     %4, x11, x11;\n\t"
		"addc.cc.u32     %5, x12, x12;\n\t"
		"addc.u32        c0, 0, 0;\n\t"
		"add.cc.u32      %3, %3, c1;\n\t"
		"addc.cc.u32     %4, %4, 0;\n\t"
		"addc.cc.u32     %5, %5, 0;\n\t"
		"addc.u32        c0, c0, 0;\n\t"

		/* red1 = carry96 || r1 >= p. */
		"setp.gt.u32     gt_hi,  %5, pp2;\n\t"
		"setp.eq.u32     eq_hi,  %5, pp2;\n\t"
		"setp.gt.u32     gt_mid, %4, pp1;\n\t"
		"setp.eq.u32     eq_mid, %4, pp1;\n\t"
		"setp.ge.u32     ge_lo,  %3, pp0;\n\t"
		"and.pred        tmp, eq_mid, ge_lo;\n\t"
		"or.pred         tmp, gt_mid, tmp;\n\t"
		"and.pred        tmp, eq_hi, tmp;\n\t"
		"or.pred         red1, gt_hi, tmp;\n\t"
		"setp.ne.u32     carry1, c0, 0;\n\t"
		"or.pred         red1, red1, carry1;\n\t"

		/* If red1, subtract p once. */
		"@red1 sub.cc.u32  %3, %3, pp0;\n\t"
		"@red1 subc.cc.u32 %4, %4, pp1;\n\t"
		"@red1 subc.u32    %5, %5, pp2;\n\t"
		"}\n\t"
		: "=r"(r00), "=r"(r01), "=r"(r02),
		  "=r"(r10), "=r"(r11), "=r"(r12)
		: "r"(x.r0.lo), "r"(x.r0.mid), "r"(x.r0.hi),
		  "r"(x.r1.lo), "r"(x.r1.mid), "r"(x.r1.hi),
		  "r"(p.lo), "r"(p.mid), "r"(p.hi)
	);

	r.r0 = make96(r00, r01, r02);
	r.r1 = make96(r10, r11, r12);

#else

	uint c;

	r.r0 = add_mod_c96(x.r0, x.r0, p, &c);
	r.r1 = add_mod96(x.r1, x.r1, p);
	if (c) r.r1 = add_u32_mod96(r.r1, 1U, p);

#endif

	return r;
}

// index of the highest set bit, -1 for 0
STATIC_INLINE int msb_index96(const cl_uint96_t x)
{
	if (x.hi != 0U)
		return 64 + 31 - (int)clz(x.hi);

	if (x.mid != 0U)
		return 32 + 31 - (int)clz(x.mid);

	return 31 - (int)clz(x.lo);
}

/*
	R mod p^2, R = 2^96, as r0 + p*r1, by doublings (no 96-bit division in the kernel).  Both paths start
	at 2^msb(p), which is below p (p is odd and not 1) and so already a valid r0 with r1 = 0, and double it
	96 - msb(p) times.
*/
STATIC_INLINE m2p96_t m2p_one96(const cl_uint96_t p)
{
	if(!p.hi)
	{
		// p < 2^64: r1 (< p) can need up to 64 bits, and for p < 2^48 R is above p^2, so r1 also needs
		// reducing mod p: the full p-radix doubling
		const int msb = msb_index96(p);
		m2p96_t x = make_m2p96(zero96(), zero96());
		if(msb < 32) x.r0.lo = 1U << msb; else x.r0.mid = 1U << (msb - 32);

		for(int i = msb; i < 96; i++)
			x = m2p_dup96(x, p);

		return x;
	}

	// p > 2^64: R / p < 2^32, so r1 is one word and each doubling only shifts a bit into it
	const int msbhi = 31 - (int)clz(p.hi);
	cl_uint96_t r0 = make96(0U, 0U, 1U << msbhi);
	uint r1 = 0U;

	for(int i = msbhi; i < 32; i++)
	{
		uint carry96;
		r0 = add96_carry(r0, r0, &carry96);
		const uint carryp = carry96 | ge96(r0, p);
		if (carryp)
		    r0 = sub96_wrap(r0, p);
		r1 = (r1 << 1) | carryp;
	}

	return make_m2p96( r0, make96(r1, 0U, 0U) );
}

/*
   r0 + p*r1 = (x0 + p*x1) * (y0 + p*y1) * R^(-1) mod p^2,
   where R = 2^96 and 0 <= x0,x1,y0,y1 < p, q = p^-1 mod R (mont_inv_pos96).

   p-radix Montgomery multiplication.  Mod p^2 the product is x0*y0 + p*(x0*y1 + x1*y0).
   * u0 = q*low96(x0*y0) mod R makes u0*p and x0*y0 agree in their low 96 bits, so exactly
     x0*y0 = u0*p + R*(t1 - v1), t1 = high96(x0*y0) < p, v1 = high96(u0*p) < p.
   * Then the product = R*(t1 - v1) + p*S (mod p^2), S = u0 + x0*y1 + x1*y0, and times R^-1:
     (t1 - v1) + p*(S*R^-1 mod p), as p*a mod p^2 only depends on a mod p.
   * S*R^-1 mod p by one Montgomery reduction: up0 = q*low96(S), S*R^-1 = high(S) - high96(up0*p)
     (mod p), high(S) = t1p (S < 2pR, so one subtraction of p brings it below p).
   * r0 = t1 - v1 mod p; when that borrows (t1 < v1) the value is r0 - p, so r1 takes one more:
     r1 = t1p - (v1p + borrow) mod p, where v1p + 1 can be exactly p.
*/
STATIC_INLINE m2p96_t m2p_mul96(const m2p96_t x, const m2p96_t y, const cl_uint96_t p, const cl_uint96_t q)
{
	const cl_uint192_t t = mul_wide96(x.r0, y.r0);
	const cl_uint96_t u0 = mul_lo96(q, t.lo);

	const cl_uint96_t t1 = t.hi;
	const cl_uint96_t v1 = mul_wide96(p, u0).hi;

	const cl_uint192_t x0y1 = mul_wide96(x.r0, y.r1);
	const cl_uint192_t x1y0 = mul_wide96(x.r1, y.r0);
	const cl_uint192_t u0w = wide_from_low96(u0);

	const cl_uint192_t x0y1u = add192_wrap(x0y1, u0w);

	uint tp_carry;
	const cl_uint192_t tp = add192_carry(x0y1u, x1y0, &tp_carry);

	cl_uint96_t t1p = tp.hi;
	if (tp_carry || ge96(t1p, p))
		t1p = sub96_wrap(t1p, p);

	const cl_uint96_t up0 = mul_lo96(q, tp.lo);
	const cl_uint96_t v1p = mul_wide96(p, up0).hi;

	uint c;
	m2p96_t z;
	z.r0 = sub_mod_c96(t1, v1, p, &c);

	cl_uint96_t y1 = v1p;
	if (c) y1 = add_u32_allow_p(y1, 1U);   // may become exactly p
	z.r1 = sub_mod96_y_le_p(t1p, y1, p);

	return z;
}

/*
	r0 + p*r1 = (x0 + p*x1)^2 * R^(-1) mod p^2, with 0 <= x0,x1 < p: m2p_mul96 with y = x, S = u0 + 2*x0*x1,
	and x0^2 by sqr_wide96.
*/
STATIC_INLINE m2p96_t m2p_square96(const m2p96_t x, const cl_uint96_t p, const cl_uint96_t q)
{
	const cl_uint192_t t = sqr_wide96(x.r0);
	const cl_uint96_t u0 = mul_lo96(q, t.lo);

	const cl_uint96_t t1 = t.hi;
	const cl_uint96_t v1 = mul_wide96(p, u0).hi;

	const cl_uint192_t x01 = mul_wide96(x.r0, x.r1);
	const cl_uint192_t u0w = wide_from_low96(u0);

	cl_uint192_t x01u = add192_wrap(x01, u0w);

	uint tp_carry;
	const cl_uint192_t tp = add192_carry(x01u, x01, &tp_carry);

	cl_uint96_t t1p = tp.hi;
	if (tp_carry || ge96(t1p, p))
		t1p = sub96_wrap(t1p, p);

	const cl_uint96_t up0 = mul_lo96(q, tp.lo);
	const cl_uint96_t v1p = mul_wide96(p, up0).hi;

	uint c;
	m2p96_t z;
	z.r0 = sub_mod_c96(t1, v1, p, &c);

	cl_uint96_t y1 = v1p;
	if (c) y1 = add_u32_allow_p(y1, 1U);   // may become exactly p
	z.r1 = sub_mod96_y_le_p(t1p, y1, p);

	return z;
}


STATIC_INLINE uint bit_test96(const cl_uint96_t x, const int bit)
{
	if (bit < 32)
		return (x.lo >> bit) & 1U;

	if (bit < 64)
		return (x.mid >> (bit - 32)) & 1U;

	return (x.hi >> (bit - 64)) & 1U;
}

STATIC_INLINE cl_uint96_t shr1_96(const cl_uint96_t x)
{
	cl_uint96_t r;
	r.lo = (x.lo >> 1) | (x.mid << 31);
	r.mid = (x.mid >> 1) | ((x.hi & 1U) << 31);
	r.hi = x.hi >> 1;
	return r;
}

STATIC_INLINE long small96_to_long(const cl_uint96_t x)
{
	return (long)( ((ulong)x.mid << 32) | x.lo );
}

/* 2^e mod p^2 in Montgomery/p-radix form, e >= 1: left to right from the top bit of e, a square per bit
   and a doubling (the Montgomery form of 2x is 2 times that of x) for a 1 bit */
STATIC_INLINE m2p96_t pow2_m2p96(const cl_uint96_t e, const m2p96_t two, const cl_uint96_t p, const cl_uint96_t q)
{
	int bit = msb_index96(e) - 1;

	m2p96_t a = two;

	while(bit >= 0)
	{
		a = m2p_square96(a, p, q);
		if (bit_test96(e, bit))
			a = m2p_dup96(a, p);
		bit--;
	}

	return a;
}

/* x * R^-1 mod p for x < R: (x - u0*p)/R = -high96(u0*p) mod p, u0 = q*x mod R.  The Wieferich quotient
   r1 of the Montgomery form of p*w is w*R mod p, so this gives w. */
STATIC_INLINE cl_uint96_t mont_get_modp96(const cl_uint96_t x, const cl_uint96_t p, const cl_uint96_t q)
{
	const cl_uint96_t u0 = mul_lo96(q, x);
	const cl_uint96_t v1 = mul_wide96(p, u0).hi;

	return sub_mod96(zero96(), v1, p);
}

STATIC_INLINE uint inv32_odd(const uint a)
{
	uint x = (3U * a) ^ 2U;  // inverse modulo 32
	x *= 2U - a * x;         // at least 10 correct bits
	x *= 2U - a * x;         // at least 20 correct bits
	x *= 2U - a * x;         // at least 32 correct bits
	return x;
}

/*
	Positive Montgomery inverse:

		q = p^(-1) mod 2^96

	one word at a time: q0 = p0^-1 mod 2^32, then q1 and q2 cancel words 1 and 2 of p*q.
*/

STATIC_INLINE cl_uint96_t mont_inv_pos96(const cl_uint96_t p)
{
	const uint p0 = p.lo;
	const uint p1 = p.mid;
	const uint p2 = p.hi;

	const uint q0 = inv32_odd(p0);

#if USE_NV_ASM

	uint q1, q2;

	asm volatile(
		"{\n\t"
		".reg .u32 carry0;\n\t"
		".reg .u32 p1q0_lo;\n\t"
		".reg .u32 p1q0_hi;\n\t"
		".reg .u32 s1;\n\t"
		".reg .u32 q1r;\n\t"
		".reg .u32 q2r;\n\t"
		".reg .u32 p0q1_lo;\n\t"
		".reg .u32 p0q1_hi;\n\t"
		".reg .u32 lowtmp;\n\t"
		".reg .u32 carry1;\n\t"
		".reg .u32 s2;\n\t"

		// carry0 = high32(p0*q0)
		"mul.hi.u32 carry0, %2, %4;\n\t"

		// p1*q0
		"mul.lo.u32 p1q0_lo, %3, %4;\n\t"
		"mul.hi.u32 p1q0_hi, %3, %4;\n\t"

		// s1 = low32(p1*q0 + carry0)
		"add.u32 s1, p1q0_lo, carry0;\n\t"

		// q1 = -low32(s1*q0)
		"mul.lo.u32 q1r, s1, %4;\n\t"
		"sub.u32 q1r, 0, q1r;\n\t"

		// p0*q1
		"mul.lo.u32 p0q1_lo, %2, q1r;\n\t"
		"mul.hi.u32 p0q1_hi, %2, q1r;\n\t"

		/*
			carry1 = high32(p0*q1 + p1*q0 + carry0)

			Overflow above 64 bits is intentionally discarded.
		*/
		"add.cc.u32 lowtmp, p0q1_lo, p1q0_lo;\n\t"
		"addc.u32 carry1, p0q1_hi, p1q0_hi;\n\t"
		"add.cc.u32 lowtmp, lowtmp, carry0;\n\t"
		"addc.u32 carry1, carry1, 0;\n\t"

		// s2 = low32(p1*q1 + p2*q0 + carry1)
		"mad.lo.u32 s2, %5, %4, carry1;\n\t"
		"mad.lo.u32 s2, %3, q1r, s2;\n\t"

		// q2 = -low32(s2*q0)
		"mul.lo.u32 q2r, s2, %4;\n\t"
		"sub.u32 q2r, 0, q2r;\n\t"

		"mov.u32 %0, q1r;\n\t"
		"mov.u32 %1, q2r;\n\t"
		"}"
		: "=r"(q1), "=r"(q2)
		: "r"(p0), "r"(p1), "r"(q0), "r"(p2)
	);

	return make96(q0, q1, q2);

#else

	const uint carry0 = mul_hi(p0, q0);

	const uint p1q0_lo = p1 * q0;
	const uint p1q0_hi = mul_hi(p1, q0);

	const uint s1 = p1q0_lo + carry0;
	const uint q1 = 0U - (s1 * q0);

	const uint p0q1_lo = p0 * q1;
	const uint p0q1_hi = mul_hi(p0, q1);

	uint lowtmp = p0q1_lo + p1q0_lo;
	uint c = (lowtmp < p0q1_lo);

	const uint old_lowtmp = lowtmp;
	lowtmp += carry0;
	c += (lowtmp < old_lowtmp);

	const uint carry1 = p0q1_hi + p1q0_hi + c;

	const uint s2 = (p1 * q1) + (p2 * q0) + carry1;
	const uint q2 = 0U - (s2 * q0);

	return make96(q0, q1, q2);

#endif
}

STATIC_INLINE uint16 make_uint16(const uint offset, const cl_uint96_t q, const m2p96_t one, const m2p96_t two)
{
	uint16 x;
	x.s0 = offset;

	x.s1 = q.lo;
	x.s2 = q.mid;
	x.s3 = q.hi;

	x.s4 = one.r0.lo;
	x.s5 = one.r0.mid;
	x.s6 = one.r0.hi;

	x.s7 = one.r1.lo;
	x.s8 = one.r1.mid;
	x.s9 = one.r1.hi;

	x.sa = two.r0.lo;
	x.sb = two.r0.mid;
	x.sc = two.r0.hi;

	x.sd = two.r1.lo;
	x.se = two.r1.mid;
	x.sf = two.r1.hi;

	return x; 
}

STATIC_INLINE void get_uint16(const cl_uint96_t low, const uint16 x, cl_uint96_t *p, cl_uint96_t *q, m2p96_t *one, m2p96_t *two)
{
	*p = add_u32_wrap(low, x.s0);
	*q = make96(x.s1, x.s2, x.s3); 
	*one = make_m2p96( make96(x.s4, x.s5, x.s6), make96(x.s7, x.s8, x.s9) );
	*two = make_m2p96( make96(x.sa, x.sb, x.sc), make96(x.sd, x.se, x.sf) );
}



/*
	Add v to the 96-bit checksum at c[0..2] (lo, mid, hi) with three global atomic adds, mod 2^96.
	Each word's carry comes from the value that word's atomic add returned, so every wrap of a word is
	counted exactly once whatever the order of the adds from other work-groups.
*/
STATIC_INLINE void atomic_add96(__global uint *c, const cl_uint96_t v)
{
	const uint old_lo = atomic_add(&c[0], v.lo);
	const uint c1 = ((uint)(old_lo + v.lo) < old_lo) ? 1U : 0U;
	const uint m = v.mid + c1;				// wraps to 0 only if v.mid = 2^32-1 and c1 = 1
	const uint cm = (m < c1) ? 1U : 0U;
	const uint old_mid = atomic_add(&c[1], m);
	const uint c2 = cm + (((uint)(old_mid + m) < old_mid) ? 1U : 0U);
	atomic_add(&c[2], v.hi + c2);
}
