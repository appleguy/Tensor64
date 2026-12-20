import sys
p=sys.argv[1]+"/benchmarks/n64/common/t64_status.c"
s=open(p).read()
s=s.replace("void t64_status_init_mode(","#if T64_PI_PWD == 0\nextern void pwd0_soakmini(unsigned);\n#define SMT(n) pwd0_soakmini(n)\n#else\n#define SMT(n) ((void)0)\n#endif\nvoid t64_status_init_mode(",1)
s=s.replace("console_set_render_mode(RENDER_MANUAL);","console_set_render_mode(RENDER_MANUAL);\n    SMT(14);",1)
s=s.replace("    wait_ms(2000);\n#ifdef T64_STATUS_FONTS_ROMFS","    wait_ms(2000);\n    SMT(15);\n#ifdef T64_STATUS_FONTS_ROMFS",1)
s=s.replace("    const char *reg_name = is_park","    SMT(16);\n    const char *reg_name = is_park",1)
open(p,'w').write(s)
print(s.count("SMT("))
s=open(p).read()
a='bool sdfs_ok = debug_init_sdfs("sd:/", -1);'
assert a in s
s=s.replace(a,'#if T64_PI_PWD == 0 || defined(T64_NO_SD)\n    bool sdfs_ok = false; /* PWD0: SD init corrupts fast PI reads */\n#else\n    '+a+'\n#endif',1)
open(p,'w').write(s)
