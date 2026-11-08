#ifndef T64_VISITOR_DEMO_BRIDGE_H
#define T64_VISITOR_DEMO_BRIDGE_H
#include "visitor_backend.h"
/* Configure before entering the shell. Driver and controls must remain valid;
 * the caller binds the real decoder and the SHA-verified tokenizer IDs. */
bool visitor_demo_configure(const visitor_driver *, const visitor_controls *,
                            visitor_encode_text, const uint8_t *system, size_t system_n);
#endif
