	.section .text
	.align 4
	.global tcm_gemm_2x2_pair_asm
	.type tcm_gemm_2x2_pair_asm, @function

/*
 * void tcm_gemm_2x2_pair_asm(const int16_t *a0, const int16_t *a1,
 *                            const int16_t *B_tcm, uint32_t bk,
 *                            int32_t *cr0, int32_t *cr1, uint32_t bn_pairs);
 *
 * Xtensa call0 ABI:
 *   a2 = a0, a3 = a1, a4 = B_tcm, a5 = bk, a6 = cr0, a7 = cr1, [sp+0] = bn_pairs
 * Computes bn_pairs adjacent column pairs of C[0..1, 2*p..2*p+1] in a single call,
 * eliminating per-pair prologue/epilogue overhead and keeping the 8x inner loop
 * completely free of stack spills.
 */
tcm_gemm_2x2_pair_asm:
	beqz	a5, .Ldone_early
	l32i	a8, a1, 0		/* bn_pairs */
	beqz	a8, .Ldone_early

	addi	a1, a1, -64
	s32i	a0,  a1, 36
	s32i	a12, a1, 40
	s32i	a13, a1, 44
	s32i	a14, a1, 48
	s32i	a15, a1, 52

	s32i	a2, a1, 0		/* a0_orig */
	s32i	a3, a1, 4		/* a1_orig */
	slli	a9, a5, 1		/* bk_bytes = bk << 1 */
	s32i	a9, a1, 16
	add	a10, a2, a9		/* a0_end */
	s32i	a10, a1, 12
	movi.n	a11, -8
	and	a11, a5, a11		/* bk & ~7 */
	addx2	a11, a11, a2		/* a0_end8 = a0_orig + ((bk & ~7) << 1) */
	s32i	a11, a1, 8
	s32i	a6, a1, 20		/* cr0 */
	s32i	a7, a1, 24		/* cr1 */
	s32i	a8, a1, 28		/* bn_pairs */
	s32i	a4, a1, 32		/* b0_cur = B_tcm */

.Lcol_pair:
	l32i	a11, a1, 20		/* cr0 */
	l32i	a12, a1, 24		/* cr1 */
	l32i.n	a7,  a11, 0		/* acc00 */
	l32i.n	a8,  a11, 4		/* acc01 */
	l32i.n	a9,  a12, 0		/* acc10 */
	l32i.n	a10, a12, 4		/* acc11 */

	l32i.n	a2,  a1, 0		/* a0 */
	l32i.n	a3,  a1, 4		/* a1 */
	l32i	a4,  a1, 32		/* b0 */
	l32i.n	a13, a1, 16		/* bk_bytes */
	add.n	a5,  a4, a13		/* b1 = b0 + bk_bytes */
	l32i.n	a6,  a1, 8		/* a0_end8 */
	bgeu	a2,  a6, .Ltail_check

.Lloop8:
	.macro DOT_STEP off
	l16si	a11, a2, \off
	l16si	a12, a3, \off
	l16si	a13, a4, \off
	l16si	a14, a5, \off
	mul16s	a15, a11, a13
	mul16s	a0,  a12, a13
	mul16s	a11, a11, a14
	mul16s	a12, a12, a14
	add.n	a7,  a7,  a15
	add.n	a9,  a9,  a0
	add.n	a8,  a8,  a11
	add.n	a10, a10, a12
	.endm

	DOT_STEP 0
	DOT_STEP 2
	DOT_STEP 4
	DOT_STEP 6
	DOT_STEP 8
	DOT_STEP 10
	DOT_STEP 12
	DOT_STEP 14

	addi	a2, a2, 16
	addi	a3, a3, 16
	addi	a4, a4, 16
	addi	a5, a5, 16
	bgeu	a2, a6, .Ltail_check
	j	.Lloop8

.Ltail_check:
	l32i.n	a6, a1, 12		/* a0_end */
	bgeu	a2, a6, .Lstore

.Ltail1:
	DOT_STEP 0
	addi.n	a2, a2, 2
	addi.n	a3, a3, 2
	addi.n	a4, a4, 2
	addi.n	a5, a5, 2
	bltu	a2, a6, .Ltail1

.Lstore:
	l32i.n	a11, a1, 20		/* cr0 */
	l32i.n	a12, a1, 24		/* cr1 */
	s32i.n	a7,  a11, 0
	s32i.n	a8,  a11, 4
	s32i.n	a9,  a12, 0
	s32i.n	a10, a12, 4
	addi.n	a11, a11, 8
	addi.n	a12, a12, 8
	s32i.n	a11, a1, 20
	s32i.n	a12, a1, 24

	l32i	a13, a1, 28		/* bn_pairs */
	addi.n	a13, a13, -1
	beqz	a13, .Ldone
	s32i	a13, a1, 28

	l32i	a14, a1, 32		/* b0_cur */
	l32i.n	a15, a1, 16		/* bk_bytes */
	addx2	a14, a15, a14		/* b0_cur += 2 * bk_bytes */
	s32i	a14, a1, 32
	j	.Lcol_pair

.Ldone:
	l32i	a0,  a1, 36
	l32i	a12, a1, 40
	l32i	a13, a1, 44
	l32i	a14, a1, 48
	l32i	a15, a1, 52
	addi	a1,  a1, 64
.Ldone_early:
	ret.n

	.size tcm_gemm_2x2_pair_asm, . - tcm_gemm_2x2_pair_asm

/*
 * void tcm_dw1x3_row_asm(const int16_t *r, const int16_t *f,
 *                        const int32_t *acc_in, int32_t *acc_out, uint32_t in_c);
 *
 * Xtensa call0 ABI:
 *   a2 = r, a3 = f, a4 = acc_in, a5 = acc_out, a6 = in_c
 * Computes acc_out[oc] = acc_in[oc] + r[oc]*f[oc] + r[oc+in_c]*f[oc+in_c]
 *                      + r[oc+2*in_c]*f[oc+2*in_c] for oc = 0..in_c-1
 * in a single 4x unrolled loop with zero stack spills inside the loop.
 */
	.align 4
	.global tcm_dw1x3_row_asm
	.type tcm_dw1x3_row_asm, @function
tcm_dw1x3_row_asm:
	beqz	a6, .Ldw_early
	addi	a1, a1, -32
	s32i.n	a0,  a1, 0
	s32i.n	a12, a1, 4
	s32i.n	a13, a1, 8
	s32i.n	a14, a1, 12
	s32i.n	a15, a1, 16

	mov.n	a8, a4			/* acc_in */
	mov.n	a9, a5			/* acc_out */
	addx4	a10, a6, a9		/* dst_end = acc_out + (in_c << 2) */
	s32i.n	a10, a1, 20
	slli	a11, a6, 1		/* c_bytes = in_c << 1 */

	mov.n	a5, a3			/* f0 */
	add.n	a3, a2, a11		/* r1 */
	add.n	a4, a3, a11		/* r2 */
	movi.n	a12, -4
	and	a12, a6, a12		/* in_c & ~3 */
	addx4	a10, a12, a9		/* dst_end4 = acc_out + ((in_c & ~3) << 2) */
	add.n	a6, a5, a11		/* f1 */
	add.n	a7, a6, a11		/* f2 */
	bgeu	a9, a10, .Ldw_tail_chk

	.macro DW_STEP off16, off32
	l16si	a11, a2, \off16
	l16si	a12, a5, \off16
	l16si	a13, a3, \off16
	l16si	a14, a6, \off16
	mul16s	a15, a11, a12
	mul16s	a0,  a13, a14
	l16si	a11, a4, \off16
	l16si	a12, a7, \off16
	l32i.n	a13, a8, \off32
	add.n	a15, a15, a0
	mul16s	a11, a11, a12
	add.n	a13, a13, a15
	add.n	a13, a13, a11
	s32i.n	a13, a9, \off32
	.endm

.Ldw_loop4:
	DW_STEP 0, 0
	DW_STEP 2, 4
	DW_STEP 4, 8
	DW_STEP 6, 12

	addi.n	a2, a2, 8
	addi.n	a3, a3, 8
	addi.n	a4, a4, 8
	addi.n	a5, a5, 8
	addi.n	a6, a6, 8
	addi.n	a7, a7, 8
	addi	a8, a8, 16
	addi	a9, a9, 16
	bgeu	a9, a10, .Ldw_tail_chk
	j	.Ldw_loop4

.Ldw_tail_chk:
	l32i.n	a10, a1, 20		/* dst_end */
	bgeu	a9, a10, .Ldw_done

.Ldw_tail1:
	DW_STEP 0, 0
	addi.n	a2, a2, 2
	addi.n	a3, a3, 2
	addi.n	a4, a4, 2
	addi.n	a5, a5, 2
	addi.n	a6, a6, 2
	addi.n	a7, a7, 2
	addi.n	a8, a8, 4
	addi.n	a9, a9, 4
	bgeu	a9, a10, .Ldw_done
	j	.Ldw_tail1

.Ldw_done:
	l32i.n	a0,  a1, 0
	l32i.n	a12, a1, 4
	l32i.n	a13, a1, 8
	l32i.n	a14, a1, 12
	l32i.n	a15, a1, 16
	addi	a1, a1, 32
.Ldw_early:
	ret.n

	.size tcm_dw1x3_row_asm, . - tcm_dw1x3_row_asm

/*
 * void tcm_dw3x3_pixel_asm(const int16_t *r0, const int16_t *r1, const int16_t *r2,
 *                          const int16_t *F_packed, const int32_t *bias_tcm,
 *                          int32_t *C_tcm, uint32_t in_c);
 *
 * Xtensa call0 ABI:
 *   a2=r0, a3=r1, a4=r2, a5=F_packed, a6=bias_tcm, a7=C_tcm, [sp+0]=in_c
 * F_packed layout: in_c channels x 9 contiguous int16 weights [row0(3), row1(3), row2(3)].
 * Computes all 9 taps of a 3x3 depthwise pixel into C_tcm 2 channels at a time
 * with zero C_tcm reloads and zero stack spills inside the loop.
 */
	.align 4
	.global tcm_dw3x3_pixel_asm
	.type tcm_dw3x3_pixel_asm, @function
tcm_dw3x3_pixel_asm:
	l32i	a11, a1, 0		/* in_c */
	beqz	a11, .Ldw3_early
	addi	a1, a1, -32
	s32i.n	a0,  a1, 0
	s32i.n	a12, a1, 4
	s32i.n	a13, a1, 8
	s32i.n	a14, a1, 12
	s32i.n	a15, a1, 16

	addx4	a10, a11, a7		/* dst_end = C_tcm + (in_c << 2) */
	s32i.n	a10, a1, 20
	slli	a8, a11, 1		/* c_bytes = in_c << 1 */
	slli	a9, a11, 2		/* two_c_bytes = in_c << 2 */
	movi.n	a12, -2
	and	a12, a11, a12		/* in_c & ~1 */
	addx4	a10, a12, a7		/* dst_end2 = C_tcm + ((in_c & ~1) << 2) */
	bgeu	a7, a10, .Ldw3_tail_chk

	.macro DW3X3_ROW2 rreg, foff0, foff1
	l16si	a11, \rreg, 0
	l16si	a12, a5, \foff0
	l16si	a13, \rreg, 2
	l16si	a0,  a5, \foff1
	mul16s	a11, a11, a12
	mul16s	a13, a13, a0
	add.n	a14, a14, a11
	add.n	a15, a15, a13

	add.n	a12, \rreg, a8
	l16si	a11, a12, 0
	l16si	a13, a12, 2
	l16si	a12, a5, (\foff0 + 2)
	l16si	a0,  a5, (\foff1 + 2)
	mul16s	a11, a11, a12
	mul16s	a13, a13, a0
	add.n	a14, a14, a11
	add.n	a15, a15, a13

	add.n	a12, \rreg, a9
	l16si	a11, a12, 0
	l16si	a13, a12, 2
	l16si	a12, a5, (\foff0 + 4)
	l16si	a0,  a5, (\foff1 + 4)
	mul16s	a11, a11, a12
	mul16s	a13, a13, a0
	add.n	a14, a14, a11
	add.n	a15, a15, a13
	.endm

.Ldw3_loop2:
	l32i.n	a14, a6, 0		/* bias[oc] */
	l32i.n	a15, a6, 4		/* bias[oc + 1] */
	DW3X3_ROW2 a2,  0, 18
	DW3X3_ROW2 a3,  6, 24
	DW3X3_ROW2 a4, 12, 30
	s32i.n	a14, a7, 0
	s32i.n	a15, a7, 4
	addi.n	a2, a2, 4
	addi.n	a3, a3, 4
	addi.n	a4, a4, 4
	addi	a5, a5, 36
	addi.n	a6, a6, 8
	addi.n	a7, a7, 8
	bgeu	a7, a10, .Ldw3_tail_chk
	j	.Ldw3_loop2

.Ldw3_tail_chk:
	l32i.n	a10, a1, 20		/* dst_end */
	bgeu	a7, a10, .Ldw3_done

	.macro DW3X3_ROW1 rreg, foff
	l16si	a11, \rreg, 0
	l16si	a12, a5, \foff
	mul16s	a11, a11, a12
	add.n	a14, a14, a11

	add.n	a12, \rreg, a8
	l16si	a11, a12, 0
	l16si	a13, a5, (\foff + 2)
	mul16s	a11, a11, a13
	add.n	a14, a14, a11

	add.n	a12, \rreg, a9
	l16si	a11, a12, 0
	l16si	a13, a5, (\foff + 4)
	mul16s	a11, a11, a13
	add.n	a14, a14, a11
	.endm

	l32i.n	a14, a6, 0
	DW3X3_ROW1 a2, 0
	DW3X3_ROW1 a3, 6
	DW3X3_ROW1 a4, 12
	s32i.n	a14, a7, 0

.Ldw3_done:
	l32i.n	a0,  a1, 0
	l32i.n	a12, a1, 4
	l32i.n	a13, a1, 8
	l32i.n	a14, a1, 12
	l32i.n	a15, a1, 16
	addi	a1, a1, 32
.Ldw3_early:
	ret.n

	.size tcm_dw3x3_pixel_asm, . - tcm_dw3x3_pixel_asm

/*
 * void requant_row_i32_to_i8_asm(const int32_t *src, int8_t *dst, uint32_t len,
 *                                int32_t mult, int32_t rshift, int32_t zp_out,
 *                                int32_t act_min, int32_t act_max);
 *
 * Xtensa call0 ABI:
 *   a2=src, a3=dst, a4=len, a5=mult, a6=rshift, a7=zp_out, [sp+0]=act_min, [sp+4]=act_max
 * Hoists rshift/round/SAR out of the loop and packs 4-byte aligned outputs into s32i stores.
 */
	.align 4
	.global requant_row_i32_to_i8_asm
	.type requant_row_i32_to_i8_asm, @function
requant_row_i32_to_i8_asm:
	beqz	a4, .Lrqs_early
	addi	a1, a1, -48
	s32i.n	a0,  a1, 0
	s32i.n	a12, a1, 4
	s32i.n	a13, a1, 8
	s32i.n	a14, a1, 12
	s32i.n	a15, a1, 16

	mov.n	a10, a2			/* src */
	mov.n	a11, a3			/* dst */
	add.n	a12, a3, a4		/* dst_end */
	s32i.n	a12, a1, 20
	mov.n	a8, a6			/* rshift */
	mov.n	a6, a7			/* zp_out */
	l32i	a7, a1, 48		/* act_min */
	l32i	a13, a1, 52		/* act_max */
	mov.n	a14, a4			/* len */
	mov.n	a4, a5			/* mult */
	movi.n	a15, 1

	blti	a8, 2, .Lrqs_slow_setup
	movi.n	a9, 31
	blt	a9, a8, .Lrqs_fill_zero

	/* Hoist round and SAR outside loop for rshift in [2, 31] */
	addi	a9, a8, -2
	ssl	a9
	sll	a9, a15			/* round = 1 << (rshift - 2) */
	addi.n	a8, a8, -1
	ssr	a8			/* SAR = rshift - 1 (invariant throughout fast path!) */

	extui	a0, a11, 0, 2
	bnez	a0, .Lrqs_fast1_chk
	blti	a14, 4, .Lrqs_fast1_chk
	movi.n	a0, -4
	and	a14, a14, a0		/* len & ~3 */
	add.n	a12, a11, a14		/* dst_end4 */

	.macro RQ_SCALAR_ELEM sh, acc_reg
	l32i.n	a3, a10, (\sh * 4)
	.byte	0x40, 0x23, 0xb2	/* mulsh a2, a3, a4 (a4=mult invariant!) */
	bltz	a2, .Lrqs_neg_\@
	add.n	a2, a2, a9
	srl	a2, a2
	add.n	a2, a2, a6
	j	.Lrqs_cl_\@
.Lrqs_neg_\@:
	mull	a3, a3, a4
	movi.n	a0, 0
	moveqz	a0, a15, a3
	sub	a0, a0, a2
	addi.n	a0, a0, -1
	add.n	a0, a0, a9
	srl	a2, a0
	neg	a2, a2
	add.n	a2, a2, a6
.Lrqs_cl_\@:
	max	a2, a2, a7
	min	a2, a2, a13
	.if \sh == 0
	extui	\acc_reg, a2, 0, 8
	.else
	extui	a2, a2, 0, 8
	slli	a2, a2, (\sh * 8)
	or	\acc_reg, \acc_reg, a2
	.endif
	.endm

.Lrqs_fast4:
	RQ_SCALAR_ELEM 0, a5
	RQ_SCALAR_ELEM 1, a5
	RQ_SCALAR_ELEM 2, a5
	RQ_SCALAR_ELEM 3, a5
	s32i.n	a5, a11, 0
	addi	a10, a10, 16
	addi.n	a11, a11, 4
	bltu	a11, a12, .Lrqs_fast4

.Lrqs_fast1_chk:
	l32i.n	a12, a1, 20		/* dst_end */
	bgeu	a11, a12, .Lrqs_done

.Lrqs_fast1:
	l32i.n	a3, a10, 0
	.byte	0x40, 0x23, 0xb2	/* mulsh a2, a3, a4 */
	bltz	a2, .Lrqs_neg1
	add.n	a2, a2, a9
	srl	a2, a2
	add.n	a2, a2, a6
	j	.Lrqs_cl1
.Lrqs_neg1:
	mull	a3, a3, a4
	movi.n	a0, 0
	moveqz	a0, a15, a3
	sub	a0, a0, a2
	addi.n	a0, a0, -1
	add.n	a0, a0, a9
	srl	a2, a0
	neg	a2, a2
	add.n	a2, a2, a6
.Lrqs_cl1:
	max	a2, a2, a7
	min	a2, a2, a13
	s8i	a2, a11, 0
	addi.n	a10, a10, 4
	addi.n	a11, a11, 1
	bltu	a11, a12, .Lrqs_fast1
	j	.Lrqs_done

.Lrqs_fill_zero:
	mov.n	a2, a6
	max	a2, a2, a7
	min	a2, a2, a13
.Lrqs_fill_loop:
	s8i	a2, a11, 0
	addi.n	a11, a11, 1
	bltu	a11, a12, .Lrqs_fill_loop
	j	.Lrqs_done

.Lrqs_slow_setup:
	s32i.n	a4, a1, 24		/* mult */
	s32i.n	a8, a1, 28		/* rshift */

.Lrqs_slow_loop:
	l32i.n	a3, a10, 0		/* acc */
	l32i.n	a4, a1, 24		/* mult */
	l32i.n	a8, a1, 28		/* rshift */
	bgez	a8, .Lrqs_r01
	movi.n	a9, -30
	movi.n	a0, 30
	blt	a8, a9, .Lrqs_sh_cap
	neg	a0, a8
.Lrqs_sh_cap:
	ssl	a0
	sll	a3, a3
	movi.n	a8, 0
.Lrqs_r01:
	.byte	0x40, 0x23, 0xb2	/* mulsh a2, a3, a4 */
	mull	a3, a3, a4
	bgez	a2, .Lrqs_r01_pos
	movi.n	a4, 0
	moveqz	a4, a15, a3
	sub	a2, a4, a2
	addi.n	a2, a2, -1
	neg	a3, a3
	beqi	a8, 1, .Lrqs_neg_r1
	slli	a4, a15, 30
	add.n	a4, a3, a4
	ssai	31
	src	a2, a2, a4
	saltu	a4, a4, a3
	addx2	a2, a4, a2
	neg	a2, a2
	add.n	a2, a2, a6
	j	.Lrqs_slow_cl
.Lrqs_neg_r1:
	extui	a3, a3, 31, 1
	add.n	a2, a3, a2
	neg	a2, a2
	add.n	a2, a2, a6
	j	.Lrqs_slow_cl
.Lrqs_r01_pos:
	beqi	a8, 1, .Lrqs_pos_r1
	slli	a4, a15, 30
	add.n	a4, a3, a4
	ssai	31
	src	a2, a2, a4
	saltu	a4, a4, a3
	addx2	a2, a4, a2
	add.n	a2, a2, a6
	j	.Lrqs_slow_cl
.Lrqs_pos_r1:
	extui	a3, a3, 31, 1
	add.n	a2, a3, a2
	add.n	a2, a2, a6
.Lrqs_slow_cl:
	max	a2, a2, a7
	min	a2, a2, a13
	s8i	a2, a11, 0
	addi.n	a10, a10, 4
	addi.n	a11, a11, 1
	bltu	a11, a12, .Lrqs_slow_loop

.Lrqs_done:
	l32i.n	a0,  a1, 0
	l32i.n	a12, a1, 4
	l32i.n	a13, a1, 8
	l32i.n	a14, a1, 12
	l32i.n	a15, a1, 16
	addi	a1, a1, 48
.Lrqs_early:
	ret.n

	.size requant_row_i32_to_i8_asm, . - requant_row_i32_to_i8_asm

/*
 * void requant_row_i32_to_i8_per_ch_asm(const int32_t *src, int8_t *dst,
 *                                       uint32_t len, const int32_t *qparams,
 *                                       int32_t zp_out, int32_t act_min,
 *                                       int32_t act_max);
 *
 * Xtensa call0 ABI:
 *   a2=src, a3=dst, a4=len, a5=qparams, a6=zp_out, a7=act_min, [sp+0]=act_max
 * Uses hardware MULSH (a2,a3,a4), MULL, MIN, MAX directly with zero stack spills.
 */
	.align 4
	.global requant_row_i32_to_i8_per_ch_asm
	.type requant_row_i32_to_i8_per_ch_asm, @function
requant_row_i32_to_i8_per_ch_asm:
	beqz	a4, .Lrq_early
	addi	a1, a1, -32
	s32i.n	a0,  a1, 0
	s32i.n	a12, a1, 4
	s32i.n	a13, a1, 8
	s32i.n	a14, a1, 12
	s32i.n	a15, a1, 16

	l32i	a13, a1, 32		/* act_max */
	mov.n	a10, a2			/* src */
	mov.n	a11, a3			/* dst */
	add.n	a12, a3, a4		/* dst_end */
	movi.n	a15, 1

.Lrq_loop:
	l32i.n	a3, a10, 0		/* acc */
	l32i.n	a4, a5, 0		/* mult */
	l32i.n	a8, a5, 4		/* rshift */
	blti	a8, 2, .Lrq_slow
	movi.n	a9, 31
	blt	a9, a8, .Lrq_zero
	.byte	0x40, 0x23, 0xb2	/* mulsh a2, a3, a4 */
	addi	a9, a8, -2
	ssl	a9
	sll	a9, a15			/* round = 1 << (rshift - 2) */
	addi.n	a8, a8, -1
	ssr	a8
	bltz	a2, .Lrq_neg_ge2
	add.n	a2, a2, a9
	srl	a2, a2
	add.n	a2, a2, a6
.Lrq_clamp:
	max	a2, a2, a7
	min	a2, a2, a13
	s8i	a2, a11, 0
	addi.n	a10, a10, 4
	addi.n	a5, a5, 8
	addi.n	a11, a11, 1
	bgeu	a11, a12, .Lrq_done
	j	.Lrq_loop

.Lrq_neg_ge2:
	mull	a3, a3, a4
	movi.n	a4, 0
	moveqz	a4, a15, a3
	sub	a4, a4, a2
	addi.n	a4, a4, -1
	add.n	a4, a4, a9
	srl	a2, a4
	neg	a2, a2
	add.n	a2, a2, a6
	j	.Lrq_clamp

.Lrq_zero:
	mov.n	a2, a6
	j	.Lrq_clamp

.Lrq_slow:
	bgez	a8, .Lrq_r01
	movi.n	a9, -30
	movi.n	a14, 30
	blt	a8, a9, .Lrq_sh_cap
	neg	a14, a8
.Lrq_sh_cap:
	ssl	a14
	sll	a3, a3
	movi.n	a8, 0
.Lrq_r01:
	.byte	0x40, 0x23, 0xb2	/* mulsh a2, a3, a4 */
	mull	a3, a3, a4
	bgez	a2, .Lrq_r01_pos
	movi.n	a4, 0
	moveqz	a4, a15, a3
	sub	a2, a4, a2
	addi.n	a2, a2, -1
	neg	a3, a3
	beqi	a8, 1, .Lrq_neg_r1
	slli	a4, a15, 30
	add.n	a4, a3, a4
	ssai	31
	src	a2, a2, a4
	saltu	a4, a4, a3
	addx2	a2, a4, a2
	neg	a2, a2
	add.n	a2, a2, a6
	j	.Lrq_clamp
.Lrq_neg_r1:
	extui	a3, a3, 31, 1
	add.n	a2, a3, a2
	neg	a2, a2
	add.n	a2, a2, a6
	j	.Lrq_clamp
.Lrq_r01_pos:
	beqi	a8, 1, .Lrq_pos_r1
	slli	a4, a15, 30
	add.n	a4, a3, a4
	ssai	31
	src	a2, a2, a4
	saltu	a4, a4, a3
	addx2	a2, a4, a2
	add.n	a2, a2, a6
	j	.Lrq_clamp
.Lrq_pos_r1:
	extui	a3, a3, 31, 1
	add.n	a2, a3, a2
	add.n	a2, a2, a6
	j	.Lrq_clamp

.Lrq_done:
	l32i.n	a0,  a1, 0
	l32i.n	a12, a1, 4
	l32i.n	a13, a1, 8
	l32i.n	a14, a1, 12
	l32i.n	a15, a1, 16
	addi	a1, a1, 32
.Lrq_early:
	ret.n

	.size requant_row_i32_to_i8_per_ch_asm, . - requant_row_i32_to_i8_per_ch_asm

	.align 4
	.global tcm_vec_gemm_4x32_asm
	.type tcm_vec_gemm_4x32_asm, @function
/*
 * void tcm_vec_gemm_4x32_asm(const int16_t *a0, const int16_t *a1,
 *                            const int16_t *a2, const int16_t *a3,
 *                            const int16_t *B_panel, int32_t *C_out, uint32_t bk);
 *
 * Call0 ABI: a2=a0, a3=a1, a4=a2, a5=a3, a6=B_panel (64B-aligned [bk][32] i16),
 *            a7=C_out (64B-aligned [4][32] i32), [sp+0]=bk (>= 1).
 * Note: requires CPENABLE bit 1 (CP1) active. Overwrites C_out with exact i32 dot products.
 */
tcm_vec_gemm_4x32_asm:
	l32i	a8, a1, 0
	beqz	a8, .Lvg4x32_early
	addi	a1, a1, -16
	s32i	a12, a1, 0
	s32i	a13, a1, 4
	s32i	a14, a1, 8
	s32i	a15, a1, 12

	srli	a9, a8, 1		/* k_pairs = bk >> 1 */
	extui	a8, a8, 0, 1		/* has_odd = bk & 1 */
	beqz	a9, .Lvg4x32_odd_only

	/* Peel first k-pair (k=0,1) with MULPA.ZERO */
	.byte 0x4f,0x06,0x81,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr0, a6 */
	.byte 0x4f,0x06,0x83,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr1, a6 */
	l16si	a10, a2, 0
	l16si	a11, a2, 2
	addi	a2, a2, 4
	l16si	a12, a3, 0
	l16si	a13, a3, 2
	addi	a3, a3, 4
	l16si	a14, a4, 0
	l16si	a15, a4, 2
	addi	a4, a4, 4
	.byte 0xcf,0xf1,0xa4,0x2e,0x79,0x8e,0x83,0x00	/* VBRD16 vr2, a10 */
	.byte 0xcf,0xf1,0xe4,0x3e,0x79,0x8e,0x83,0x00	/* VBRD16 vr3, a11 */
	.byte 0xcf,0xf1,0x24,0x4f,0x79,0x8e,0x83,0x00	/* VBRD16 vr4, a12 */
	.byte 0xcf,0xf1,0x64,0x5f,0x79,0x8e,0x83,0x00	/* VBRD16 vr5, a13 */
	.byte 0xcf,0xf1,0xa4,0x6f,0x79,0x8e,0x83,0x00	/* VBRD16 vr6, a14 */
	.byte 0xcf,0xf1,0xe4,0x7f,0x79,0x8e,0x83,0x00	/* VBRD16 vr7, a15 */
	l16si	a10, a5, 0
	l16si	a11, a5, 2
	addi	a5, a5, 4
	.byte 0xcf,0xf1,0xa4,0x8e,0x79,0x8e,0x83,0x00	/* VBRD16 vr8, a10 */
	.byte 0xcf,0xf1,0xe4,0x9e,0x79,0x8e,0x83,0x00	/* VBRD16 vr9, a11 */
	.byte 0x9e,0x75,0x68,0x50,0x0b,0x01,0x08,0x00,0xc7,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ZERO va0 */
	.byte 0x9e,0x75,0x68,0x50,0x0b,0x81,0x10,0x00,0x47,0x09,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ZERO va1 */
	.byte 0x9e,0x75,0x68,0x50,0x0b,0x01,0x19,0x00,0xc7,0x09,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ZERO va2 */
	.byte 0x9e,0x75,0x68,0x50,0x0b,0x81,0x21,0x00,0x47,0x0a,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ZERO va3 */
	addi	a9, a9, -1
	beqz	a9, .Lvg4x32_check_odd

.Lvg4x32_loop:
	.byte 0x4f,0x06,0x81,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr0, a6 */
	.byte 0x4f,0x06,0x83,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr1, a6 */
	l16si	a10, a2, 0
	l16si	a11, a2, 2
	addi	a2, a2, 4
	l16si	a12, a3, 0
	l16si	a13, a3, 2
	addi	a3, a3, 4
	l16si	a14, a4, 0
	l16si	a15, a4, 2
	addi	a4, a4, 4
	.byte 0xcf,0xf1,0xa4,0x2e,0x79,0x8e,0x83,0x00	/* VBRD16 vr2, a10 */
	.byte 0xcf,0xf1,0xe4,0x3e,0x79,0x8e,0x83,0x00	/* VBRD16 vr3, a11 */
	.byte 0xcf,0xf1,0x24,0x4f,0x79,0x8e,0x83,0x00	/* VBRD16 vr4, a12 */
	.byte 0xcf,0xf1,0x64,0x5f,0x79,0x8e,0x83,0x00	/* VBRD16 vr5, a13 */
	.byte 0xcf,0xf1,0xa4,0x6f,0x79,0x8e,0x83,0x00	/* VBRD16 vr6, a14 */
	.byte 0xcf,0xf1,0xe4,0x7f,0x79,0x8e,0x83,0x00	/* VBRD16 vr7, a15 */
	l16si	a10, a5, 0
	l16si	a11, a5, 2
	addi	a5, a5, 4
	.byte 0xcf,0xf1,0xa4,0x8e,0x79,0x8e,0x83,0x00	/* VBRD16 vr8, a10 */
	.byte 0xcf,0xf1,0xe4,0x9e,0x79,0x8e,0x83,0x00	/* VBRD16 vr9, a11 */
	.byte 0x8e,0x75,0x68,0x50,0x0b,0x01,0x08,0x00,0xc7,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ACC va0 */
	.byte 0x8e,0x75,0x68,0x50,0x0b,0x81,0x10,0x00,0x47,0x09,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ACC va1 */
	.byte 0x8e,0x75,0x68,0x50,0x0b,0x01,0x19,0x00,0xc7,0x09,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ACC va2 */
	.byte 0x8e,0x75,0x68,0x50,0x0b,0x81,0x21,0x00,0x47,0x0a,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ACC va3 */
	addi	a9, a9, -1
	bnez	a9, .Lvg4x32_loop

.Lvg4x32_check_odd:
	beqz	a8, .Lvg4x32_store
	.byte 0x4f,0x06,0x81,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr0, a6 */
	movi	a10, 0
	.byte 0xcf,0xf1,0xa4,0x1e,0x79,0x8e,0x83,0x00	/* VBRD16 vr1, a10 (zero) */
	l16si	a10, a2, 0
	.byte 0xcf,0xf1,0xa4,0x2e,0x79,0x8e,0x83,0x00	/* VBRD16 vr2, a10 */
	l16si	a10, a3, 0
	.byte 0xcf,0xf1,0xa4,0x4e,0x79,0x8e,0x83,0x00	/* VBRD16 vr4, a10 */
	l16si	a10, a4, 0
	.byte 0xcf,0xf1,0xa4,0x6e,0x79,0x8e,0x83,0x00	/* VBRD16 vr6, a10 */
	l16si	a10, a5, 0
	.byte 0xcf,0xf1,0xa4,0x8e,0x79,0x8e,0x83,0x00	/* VBRD16 vr8, a10 */
	.byte 0x8e,0x75,0x68,0x50,0x0b,0x01,0x08,0x00,0x47,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ACC va0 odd */
	.byte 0x8e,0x75,0x68,0x50,0x0b,0x81,0x10,0x00,0x47,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ACC va1 odd */
	.byte 0x8e,0x75,0x68,0x50,0x0b,0x01,0x19,0x00,0x47,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ACC va2 odd */
	.byte 0x8e,0x75,0x68,0x50,0x0b,0x81,0x21,0x00,0x47,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ACC va3 odd */
	j	.Lvg4x32_store

.Lvg4x32_odd_only:
	.byte 0x4f,0x06,0x81,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr0, a6 */
	movi	a10, 0
	.byte 0xcf,0xf1,0xa4,0x1e,0x79,0x8e,0x83,0x00	/* VBRD16 vr1, a10 (zero) */
	l16si	a10, a2, 0
	.byte 0xcf,0xf1,0xa4,0x2e,0x79,0x8e,0x83,0x00	/* VBRD16 vr2, a10 */
	l16si	a10, a3, 0
	.byte 0xcf,0xf1,0xa4,0x4e,0x79,0x8e,0x83,0x00	/* VBRD16 vr4, a10 */
	l16si	a10, a4, 0
	.byte 0xcf,0xf1,0xa4,0x6e,0x79,0x8e,0x83,0x00	/* VBRD16 vr6, a10 */
	l16si	a10, a5, 0
	.byte 0xcf,0xf1,0xa4,0x8e,0x79,0x8e,0x83,0x00	/* VBRD16 vr8, a10 */
	.byte 0x9e,0x75,0x68,0x50,0x0b,0x01,0x08,0x00,0x47,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ZERO va0 odd */
	.byte 0x9e,0x75,0x68,0x50,0x0b,0x81,0x10,0x00,0x47,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ZERO va1 odd */
	.byte 0x9e,0x75,0x68,0x50,0x0b,0x01,0x19,0x00,0x47,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ZERO va2 odd */
	.byte 0x9e,0x75,0x68,0x50,0x0b,0x81,0x21,0x00,0x47,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ZERO va3 odd */

.Lvg4x32_store:
	.byte 0x8f,0xf1,0x64,0xa5,0x79,0xae,0x83,0x00	/* MOVVRW.L vr10, va0 */
	.byte 0x8f,0xf1,0xe4,0xb5,0x79,0xae,0x83,0x00	/* MOVVRW.H vr11, va0 */
	.byte 0xaf,0xf1,0x64,0xc5,0x79,0xae,0x83,0x00	/* MOVVRW.L vr12, va1 */
	.byte 0xaf,0xf1,0xe4,0xd5,0x79,0xae,0x83,0x00	/* MOVVRW.H vr13, va1 */
	.byte 0xcf,0xf1,0x64,0xe5,0x79,0xae,0x83,0x00	/* MOVVRW.L vr14, va2 */
	.byte 0xcf,0xf1,0xe4,0xf5,0x79,0xae,0x83,0x00	/* MOVVRW.H vr15, va2 */
	.byte 0xef,0xf1,0x64,0x05,0x7d,0xae,0x83,0x00	/* MOVVRW.L vr16, va3 */
	.byte 0xef,0xf1,0xe4,0x15,0x7d,0xae,0x83,0x00	/* MOVVRW.H vr17, va3 */
	.byte 0x4f,0x57,0x95,0x05,0x81,0x09,0x5a,0x00	/* VST64.IP vr10, a7 */
	.byte 0x4f,0x57,0x97,0x05,0x81,0x09,0x5a,0x00	/* VST64.IP vr11, a7 */
	.byte 0x4f,0x57,0x99,0x05,0x81,0x09,0x5a,0x00	/* VST64.IP vr12, a7 */
	.byte 0x4f,0x57,0x9b,0x05,0x81,0x09,0x5a,0x00	/* VST64.IP vr13, a7 */
	.byte 0x4f,0x57,0x9d,0x05,0x81,0x09,0x5a,0x00	/* VST64.IP vr14, a7 */
	.byte 0x4f,0x57,0x9f,0x05,0x81,0x09,0x5a,0x00	/* VST64.IP vr15, a7 */
	.byte 0x4f,0x57,0xa1,0x05,0x81,0x09,0x5a,0x00	/* VST64.IP vr16, a7 */
	.byte 0x4f,0x57,0xa3,0x05,0x81,0x09,0x5a,0x00	/* VST64.IP vr17, a7 */

	l32i	a12, a1, 0
	l32i	a13, a1, 4
	l32i	a14, a1, 8
	l32i	a15, a1, 12
	addi	a1, a1, 16
.Lvg4x32_early:
	ret
	.size tcm_vec_gemm_4x32_asm, . - tcm_vec_gemm_4x32_asm

	.align 4
	.global tcm_vec_dw3x3_block32_asm
	.type tcm_vec_dw3x3_block32_asm, @function
/*
 * void tcm_vec_dw3x3_block32_asm(const int16_t *r0, const int16_t *r1,
 *                                const int16_t *r2, const int16_t *f_base,
 *                                int32_t *C_out, uint32_t in_c_bytes);
 *
 * Call0 ABI: a2=r0, a3=r1, a4=r2, a5=f_base, a6=C_out, a7=in_c_bytes.
 * All pointers must be 64B-aligned and in_c_bytes a multiple of 64.
 */
tcm_vec_dw3x3_block32_asm:
	addi	a8, a7, -64		/* delta after +64 post-inc VLD64.IP */

	/* Pair 0: (r0[0], r0[1]) * (f[0], f[1]) */
	.byte 0x4f,0x02,0x81,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr0, a2 */
	add	a2, a2, a8
	.byte 0x4f,0x02,0x83,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr1, a2 */
	add	a2, a2, a8
	.byte 0x4f,0x05,0x85,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr2, a5 */
	add	a5, a5, a8
	.byte 0x4f,0x05,0x87,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr3, a5 */
	add	a5, a5, a8
	.byte 0x9e,0x75,0x68,0x50,0x0b,0x01,0x00,0x01,0x47,0x18,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ZERO va0, vr0, vr2, vr1, vr3 */

	/* Pair 1: (r0[2], r1[0]) * (f[2], f[3]) */
	.byte 0x4f,0x02,0x81,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr0, a2 */
	.byte 0x4f,0x03,0x83,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr1, a3 */
	add	a3, a3, a8
	.byte 0x4f,0x05,0x85,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr2, a5 */
	add	a5, a5, a8
	.byte 0x4f,0x05,0x87,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr3, a5 */
	add	a5, a5, a8
	.byte 0x8e,0x75,0x68,0x50,0x0b,0x01,0x00,0x01,0x47,0x18,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ACC  va0, vr0, vr2, vr1, vr3 */

	/* Pair 2: (r1[1], r1[2]) * (f[4], f[5]) */
	.byte 0x4f,0x03,0x81,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr0, a3 */
	add	a3, a3, a8
	.byte 0x4f,0x03,0x83,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr1, a3 */
	.byte 0x4f,0x05,0x85,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr2, a5 */
	add	a5, a5, a8
	.byte 0x4f,0x05,0x87,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr3, a5 */
	add	a5, a5, a8
	.byte 0x8e,0x75,0x68,0x50,0x0b,0x01,0x00,0x01,0x47,0x18,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ACC  va0, vr0, vr2, vr1, vr3 */

	/* Pair 3: (r2[0], r2[1]) * (f[6], f[7]) */
	.byte 0x4f,0x04,0x81,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr0, a4 */
	add	a4, a4, a8
	.byte 0x4f,0x04,0x83,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr1, a4 */
	add	a4, a4, a8
	.byte 0x4f,0x05,0x85,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr2, a5 */
	add	a5, a5, a8
	.byte 0x4f,0x05,0x87,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr3, a5 */
	add	a5, a5, a8
	.byte 0x8e,0x75,0x68,0x50,0x0b,0x01,0x00,0x01,0x47,0x18,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ACC  va0, vr0, vr2, vr1, vr3 */

	/* Tap 8: r2[2] * f[8] + 0*0 */
	.byte 0x4f,0x04,0x81,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr0, a4 */
	.byte 0x4f,0x05,0x85,0x05,0x80,0x09,0x5a,0x00	/* VLD64.IP vr2, a5 */
	movi	a9, 0
	.byte 0xcf,0xf1,0x64,0x1e,0x79,0x8e,0x83,0x00	/* VBRD16 vr1, a9 */
	.byte 0x8e,0x75,0x68,0x50,0x0b,0x01,0x00,0x01,0x47,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02	/* MULPA.ACC  va0, vr0, vr2, vr1, vr1 */

	.byte 0x8f,0xf1,0x64,0xa5,0x79,0xae,0x83,0x00	/* MOVVRW.L vr10, va0 */
	.byte 0x8f,0xf1,0xe4,0xb5,0x79,0xae,0x83,0x00	/* MOVVRW.H vr11, va0 */
	.byte 0x4f,0x56,0x95,0x05,0x81,0x09,0x5a,0x00	/* VST64.IP vr10, a6 */
	.byte 0x4f,0x56,0x97,0x05,0x81,0x09,0x5a,0x00	/* VST64.IP vr11, a6 */
	ret
	.size tcm_vec_dw3x3_block32_asm, . - tcm_vec_dw3x3_block32_asm
