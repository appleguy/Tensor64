from pathlib import Path
p=Path("rsp_fine_vec2.c");s=p.read_text()
a="DEFINE_RSP_UCODE(rsp_fine_vec2);"
assert a in s
s=s.replace(a,"""#if LIFE_RSP_DUAL
DEFINE_RSP_UCODE(rsp_fine_vec2_dual);
#else
DEFINE_RSP_UCODE(rsp_fine_vec2);
#endif""")
a="overlay=rspq_overlay_register(&rsp_fine_vec2);"
assert a in s
s=s.replace(a,"""#if LIFE_RSP_DUAL
    overlay=rspq_overlay_register(&rsp_fine_vec2_dual);
#else
    overlay=rspq_overlay_register(&rsp_fine_vec2);
#endif""")
p.write_text(s)
p=Path("rsp_probe.mk");s=p.read_text()
a="LIFE_RSP_VEC2 ?= 0";assert a in s
s=s.replace(a,a+"\nLIFE_RSP_DUAL ?= 0")
a="-DLIFE_RSP_VEC2=$(LIFE_RSP_VEC2)";assert a in s
s=s.replace(a,a+" -DLIFE_RSP_DUAL=$(LIFE_RSP_DUAL)")
a="RSP_OBJECT = $(BUILD_DIR)/rsp_fine_vec2.o"
assert a in s
s=s.replace(a,"""ifeq ($(LIFE_RSP_DUAL),1)
RSP_OBJECT = $(BUILD_DIR)/rsp_fine_vec2_dual.o
else
RSP_OBJECT = $(BUILD_DIR)/rsp_fine_vec2.o
endif""")
a="$(BUILD_DIR)/rsp_fine_vec2.o: rsp_fine_vec2.S"
assert a in s
s=s.replace(a,a+"\n$(BUILD_DIR)/rsp_fine_vec2_dual.o: rsp_fine_vec2_dual.S")
p.write_text(s)
print("Dual-issue probe build opt-in wired")
