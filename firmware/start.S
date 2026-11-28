#include "apu_config.h"

	.section .ResetVector.text, "ax"
	.align 4
	.global _ResetVector
_ResetVector:
	j	_reset_trampoline

	.align 4
	.literal_position

	.align 4
_reset_trampoline:
	/* Interrupts off, UM=1 (user vector mode), WOE=0 (call0 ABI), INTLEVEL=15 */
	movi	a0, 0x0000002f
	wsr.ps	a0
	rsync

	movi	a0, 0
	wsr.intenable a0
	rsync

	/* Set VECBASE to start of SRAM (0x60000000 / 0x68000000) */
	movi	a0, SRAM_BASE
	wsr.vecbase a0
	rsync

	/* Zero BSS before calling C */
	movi	a2, _bss_start
	movi	a3, _bss_end
	movi	a4, 0
	bgeu	a2, a3, 2f
1:
	s32i	a4, a2, 0
	addi	a2, a2, 4
	bltu	a2, a3, 1b
2:
	/* Stack top (16-byte aligned) */
	movi	a1, _stack_top

	/* Clear return addr and call apu_main */
	movi	a0, 0
	movi	a4, apu_main
	callx0	a4

_halt_loop:
	waiti	0
	j	_halt_loop

/* Exception vectors: cover both non-windowed (0x200..0x280) and windowed (0x300..0x3c0) XEA2 offsets */
	.section .sram_vectors, "ax"
	.align 1024
	.global _VecBase
_VecBase:
	/* +0x000 */
	j	_bad_vec

	.org _VecBase + 0x178
	rfi	2

	.org _VecBase + 0x180
	rfi	3

	.org _VecBase + 0x1b8
	rfi	4

	.org _VecBase + 0x1c0
	movi	a2, 0x1c0
	j	_exc_dump

	.org _VecBase + 0x1f8
	rfi	6

	.org _VecBase + 0x200
	movi	a2, 0x200
	j	_exc_dump

	.org _VecBase + 0x238
	movi	a2, 0x238
	j	_exc_dump

	.org _VecBase + 0x240
	movi	a2, 0x240
	j	_exc_dump

	.org _VecBase + 0x278
	movi	a2, 0x278
	j	_exc_dump

	.org _VecBase + 0x280
	movi	a2, 0x280
	j	_exc_dump

	.org _VecBase + 0x2c0
	movi	a2, 0x2c0
	j	_exc_dump

	.org _VecBase + 0x300
	movi	a2, 0x300
	j	_exc_dump

	.org _VecBase + 0x340
	movi	a2, 0x340
	j	_exc_dump

	.org _VecBase + 0x380
	movi	a2, 0x380
	j	_exc_dump

	.org _VecBase + 0x3c0
	movi	a2, 0x3c0
	j	_exc_dump

	.text
	.literal_position

	.bss
	.align 4
	.global apu_probe_active
	.global apu_probe_caught
	.global apu_probe_cause
	.global apu_probe_epc
	.global apu_probe_vaddr
	.global apu_probe_vec
apu_probe_active:	.word 0
apu_probe_caught:	.word 0
apu_probe_cause:	.word 0
apu_probe_epc:		.word 0
apu_probe_vaddr:	.word 0
apu_probe_vec:		.word 0
apu_probe_resume_pc:	.word 0
apu_probe_saved_sp:	.word 0

	.text
	.align 4
_bad_vec:
	movi	a2, 0x000
_exc_dump:
	movi	a3, apu_probe_active
	l32i	a4, a3, 0
	beqz	a4, _exc_fatal

	/* Non-fatal probe exception catch */
	movi	a4, 0
	s32i	a4, a3, 0
	movi	a4, 1
	movi	a3, apu_probe_caught
	s32i	a4, a3, 0
	movi	a3, apu_probe_vec
	s32i	a2, a3, 0
	rsr.exccause a4
	movi	a3, apu_probe_cause
	s32i	a4, a3, 0
	rsr.epc1 a4
	movi	a3, apu_probe_epc
	s32i	a4, a3, 0
	rsr.excvaddr a4
	movi	a3, apu_probe_vaddr
	s32i	a4, a3, 0
	movi	a3, apu_probe_saved_sp
	l32i	a1, a3, 0
	movi	a3, apu_probe_resume_pc
	l32i	a4, a3, 0
	wsr.epc1 a4
	movi	a4, 0x0000002f
	wsr.ps	a4
	rsync
	memw
	rfe

_exc_fatal:
	movi	a3, TRACE_BASE + 0xff00
	s32i	a2, a3, 0
	rsr.exccause a4
	s32i	a4, a3, 4
	rsr.excvaddr a4
	s32i	a4, a3, 8
	rsr.epc1 a4
	s32i	a4, a3, 12
	rsr.ps a4
	s32i	a4, a3, 16
	memw
100:
	waiti	0
	j	100b

/*
 * int apu_probe_read32(uint32_t addr, uint32_t *out)
 * Returns 0 on success (*out = value), or -1 on caught exception.
 */
	.align 4
	.global apu_probe_read32
apu_probe_read32:
	addi	a1, a1, -32
	s32i	a0, a1, 0
	s32i	a12, a1, 4
	s32i	a13, a1, 8
	s32i	a14, a1, 12
	s32i	a15, a1, 16

	movi	a4, apu_probe_saved_sp
	s32i	a1, a4, 0
	movi	a4, .Lpr32_catch
	movi	a5, apu_probe_resume_pc
	s32i	a4, a5, 0
	movi	a4, 0
	movi	a5, apu_probe_caught
	s32i	a4, a5, 0
	movi	a4, 1
	movi	a5, apu_probe_active
	s32i	a4, a5, 0
	memw
	rsync

	l32i	a4, a2, 0
	memw

	movi	a5, apu_probe_active
	movi	a6, 0
	s32i	a6, a5, 0
	memw
	beqz	a3, 1f
	s32i	a4, a3, 0
1:
	movi	a2, 0
	j	.Lpr32_done

.Lpr32_catch:
	movi	a2, -1

.Lpr32_done:
	l32i	a0, a1, 0
	l32i	a12, a1, 4
	l32i	a13, a1, 8
	l32i	a14, a1, 12
	l32i	a15, a1, 16
	addi	a1, a1, 32
	ret

/*
 * int apu_probe_write32(uint32_t addr, uint32_t val)
 * Returns 0 on success, or -1 on caught exception.
 */
	.align 4
	.global apu_probe_write32
apu_probe_write32:
	addi	a1, a1, -32
	s32i	a0, a1, 0
	s32i	a12, a1, 4
	s32i	a13, a1, 8
	s32i	a14, a1, 12
	s32i	a15, a1, 16

	movi	a4, apu_probe_saved_sp
	s32i	a1, a4, 0
	movi	a4, .Lpw32_catch
	movi	a5, apu_probe_resume_pc
	s32i	a4, a5, 0
	movi	a4, 0
	movi	a5, apu_probe_caught
	s32i	a4, a5, 0
	movi	a4, 1
	movi	a5, apu_probe_active
	s32i	a4, a5, 0
	memw
	rsync

	s32i	a3, a2, 0
	memw

	movi	a5, apu_probe_active
	movi	a6, 0
	s32i	a6, a5, 0
	memw
	movi	a2, 0
	j	.Lpw32_done

.Lpw32_catch:
	movi	a2, -1

.Lpw32_done:
	l32i	a0, a1, 0
	l32i	a12, a1, 4
	l32i	a13, a1, 8
	l32i	a14, a1, 12
	l32i	a15, a1, 16
	addi	a1, a1, 32
	ret

/*
 * int apu_probe_exec(void (*fn)(void))
 * Returns 0 on success, or -1 on caught exception.
 */
	.align 4
	.global apu_probe_exec
apu_probe_exec:
	addi	a1, a1, -32
	s32i	a0, a1, 0
	s32i	a12, a1, 4
	s32i	a13, a1, 8
	s32i	a14, a1, 12
	s32i	a15, a1, 16

	movi	a4, apu_probe_saved_sp
	s32i	a1, a4, 0
	movi	a4, .Lpexec_catch
	movi	a5, apu_probe_resume_pc
	s32i	a4, a5, 0
	movi	a4, 0
	movi	a5, apu_probe_caught
	s32i	a4, a5, 0
	movi	a4, 1
	movi	a5, apu_probe_active
	s32i	a4, a5, 0
	memw
	rsync

	callx0	a2
	memw

	movi	a5, apu_probe_active
	movi	a6, 0
	s32i	a6, a5, 0
	memw
	movi	a2, 0
	j	.Lpexec_done

.Lpexec_catch:
	movi	a2, -1

.Lpexec_done:
	l32i	a0, a1, 0
	l32i	a12, a1, 4
	l32i	a13, a1, 8
	l32i	a14, a1, 12
	l32i	a15, a1, 16
	addi	a1, a1, 32
	ret

	.text
	.align 4
	.global apu_call_on_stack
/* uint32_t apu_call_on_stack(uint32_t new_sp, uint32_t (*fn)(void *), void *ctx) */
apu_call_on_stack:
	addi	a2, a2, -16
	s32i	a0, a2, 12
	s32i	a1, a2, 8
	mov	a1, a2
	mov	a2, a4
	callx0	a3
	l32i	a0, a1, 12
	l32i	a1, a1, 8
	ret
