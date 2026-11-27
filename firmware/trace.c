#include "trace.h"
#include "apu_config.h"

static uint32_t trace_pos;

static void trace_putc(char c)
{
	volatile char *buf = (volatile char *)(uintptr_t)TRACE_BASE;

	if (trace_pos >= TRACE_SIZE - 0x200U)
		trace_pos = 0;
	buf[trace_pos++] = c;
	buf[trace_pos] = '\0';
}

void trace_init(void)
{
	volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)TRACE_BASE;
	for (uint32_t i = 0; i < (TRACE_SIZE - 0x200U) / 4U; i++)
		p[i] = 0;
	trace_pos = 0;
	__asm__ __volatile__("memw" ::: "memory");
}

void trace_puts(const char *s)
{
	while (*s)
		trace_putc(*s++);
	__asm__ __volatile__("memw" ::: "memory");
}

void trace_hex32(const char *prefix, uint32_t v)
{
	static const char hex[] = "0123456789abcdef";
	trace_puts(prefix);
	trace_puts("0x");
	for (int shift = 28; shift >= 0; shift -= 4)
		trace_putc(hex[(v >> shift) & 0xfU]);
	trace_putc('\n');
	__asm__ __volatile__("memw" ::: "memory");
}

void trace_dec(const char *prefix, uint32_t v)
{
	char tmp[12];
	int idx = 0;
	trace_puts(prefix);
	if (v == 0U) {
		trace_putc('0');
	} else {
		while (v > 0U) {
			/* Base-ISA divmod by 10 (no libgcc helper needed) */
			uint32_t q = 0;
			uint32_t rem = 0;
			for (int b = 31; b >= 0; b--) {
				rem = (rem << 1) | ((v >> b) & 1U);
				if (rem >= 10U) {
					rem -= 10U;
					q |= (1U << b);
				}
			}
			tmp[idx++] = (char)('0' + rem);
			v = q;
		}
		while (idx > 0)
			trace_putc(tmp[--idx]);
	}
	trace_putc('\n');
	__asm__ __volatile__("memw" ::: "memory");
}
