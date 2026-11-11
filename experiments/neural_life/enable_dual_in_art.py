from pathlib import Path
p=Path("Makefile");s=p.read_text()
a="LIFE_RSP_VEC2 ?= 0";assert a in s;s=s.replace(a,a+"\nLIFE_RSP_DUAL ?= 0")
a="-DLIFE_RSP_VEC2=$(LIFE_RSP_VEC2)";assert a in s;s=s.replace(a,a+" -DLIFE_RSP_DUAL=$(LIFE_RSP_DUAL)")
a="OBJS += $(BUILD_DIR)/rsp_fine_vec2.o $(BUILD_DIR)/rsp_fine_vec2_c.o";assert a in s
s=s.replace(a,"""ifeq ($(LIFE_RSP_DUAL),1)
OBJS += $(BUILD_DIR)/rsp_fine_vec2_dual.o $(BUILD_DIR)/rsp_fine_vec2_c.o
else
"""+a+"\nendif")
a="$(BUILD_DIR)/rsp_fine_vec2.o: rsp_fine_vec2.S";assert a in s
s=s.replace(a,a+"\n$(BUILD_DIR)/rsp_fine_vec2_dual.o: rsp_fine_vec2_dual.S")
p.write_text(s)
print("Dual-issue art opt-in wired")
