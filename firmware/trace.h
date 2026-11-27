#ifndef TRACE_H
#define TRACE_H

#include <stdint.h>

void trace_init(void);
void trace_puts(const char *s);
void trace_hex32(const char *prefix, uint32_t v);
void trace_dec(const char *prefix, uint32_t v);

#endif
