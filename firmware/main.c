#include "apu_config.h"
#include "hw_probe.h"
#include "trace.h"
#include "virtio_rpmsg.h"
#include "ops.h"

static inline uint32_t read_ccount_main(void)
{
	uint32_t c;
	__asm__ __volatile__("rsr.ccount %0" : "=a"(c));
	return c;
}

void apu_main(void)
{
	trace_init();
	trace_puts("MT8183 VP6 APU firmware online\n");
	trace_dec("Core ID: ", CORE_ID);
	trace_hex32("SRAM Base: ", SRAM_BASE);
	trace_hex32("CCOUNT at boot: ", read_ccount_main());
	hw_probe_run();

	rpmsg_transport_init();
	rpmsg_announce_service(APU_RPMSG_NAME, APU_EPT_ADDR);

	trace_puts("Entering RPMsg dispatch loop\n");
	for (;;) {
		while (rpmsg_poll_once(apu_handle_rpmsg))
			;
	}
}
