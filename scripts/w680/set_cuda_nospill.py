#!/usr/bin/env python3
"""Set NVIDIA DRS "CUDA - Sysmem Fallback Policy" (0x10ECECC9) to 1 (prefer no
sysmem fallback) on a user profile bound to given executables.

Ids and struct layouts come from NVIDIA/nvapi main: nvapi_interface.h
(NvAPI_DRS_* interface ids) and nvapi.h (NVDRS_SETTING_V1, NVDRS_APPLICATION_V4,
NVDRS_PROFILE_V1, NVAPI_UNICODE_STRING_MAX, NVAPI_BINARY_DATA_MAX).

0x10ECECC9 is an "NVCPL-only" setting: the legacy DRS entry point (0x577DD202)
answers NVAPI_SETTING_NOT_FOUND (-160) for it, so the extended entry point
(0x8A2CF5F5) is used when the driver exposes it, with the legacy one as fallback.

Usage on Windows (W680):
  C:\\w680\\t64\\Scripts\\python.exe set_cuda_nospill.py            # apply + read back
  C:\\w680\\t64\\Scripts\\python.exe set_cuda_nospill.py --check    # read back only
  python3 set_cuda_nospill.py --selftest                            # struct layout check

Exit code 0 only when the setting reads back as 1 on the profile.
"""

import argparse
import ctypes
import platform
import sys

NVAPI_UNICODE_STRING_MAX = 2048          # nvapi.h
NVAPI_BINARY_DATA_MAX = 4096             # nvapi.h
NVDRS_DWORD_TYPE = 0                     # _NVDRS_SETTING_TYPE
NVDRS_CURRENT_PROFILE_LOCATION = 0       # _NVDRS_SETTING_LOCATION

U32 = ctypes.c_uint32
SETTING_VALUE_UNION_SIZE = 4 + NVAPI_BINARY_DATA_MAX   # NVDRS_BINARY_SETTING is 4100


class NVDRS_PROFILE(ctypes.Structure):
    _pack_ = 4
    _layout_ = "ms"
    _fields_ = [
        ("version", U32),
        ("profileName", ctypes.c_uint16 * NVAPI_UNICODE_STRING_MAX),
        ("gpuSupport", U32),
        ("isPredefined", U32),
        ("numOfApps", U32),
        ("numOfSettings", U32),
    ]


class NVDRS_APPLICATION(ctypes.Structure):
    # _NVDRS_APPLICATION_V4
    _pack_ = 4
    _layout_ = "ms"
    _fields_ = [
        ("version", U32),
        ("isPredefined", U32),
        ("appName", ctypes.c_uint16 * NVAPI_UNICODE_STRING_MAX),
        ("userFriendlyName", ctypes.c_uint16 * NVAPI_UNICODE_STRING_MAX),
        ("launcher", ctypes.c_uint16 * NVAPI_UNICODE_STRING_MAX),
        ("fileInFolder", ctypes.c_uint16 * NVAPI_UNICODE_STRING_MAX),
        ("flags", U32),          # isMetro:1, isCommandLine:1, reserved:30
        ("commandLine", ctypes.c_uint16 * NVAPI_UNICODE_STRING_MAX),
    ]


class NVDRS_SETTING(ctypes.Structure):
    # _NVDRS_SETTING_V1; the two unions are kept as raw bytes of the largest
    # member (NVDRS_BINARY_SETTING) so ctypes size matches #pragma pack(push, 4).
    _pack_ = 4
    _layout_ = "ms"
    _fields_ = [
        ("version", U32),
        ("settingName", ctypes.c_uint16 * NVAPI_UNICODE_STRING_MAX),
        ("settingId", U32),
        ("settingType", U32),
        ("settingLocation", U32),
        ("isCurrentPredefined", U32),
        ("isPredefinedValid", U32),
        ("predefinedValue", ctypes.c_uint8 * SETTING_VALUE_UNION_SIZE),
        ("currentValue", ctypes.c_uint8 * SETTING_VALUE_UNION_SIZE),
    ]


def _ver(struct_type, n):
    # MAKE_NVAPI_VERSION(typeName, ver) = sizeof(typeName) | (ver << 16)
    return ((ctypes.sizeof(struct_type) & 0xFFFF) | (n << 16)) & 0xFFFFFFFF


NVDRS_PROFILE_VER = _ver(NVDRS_PROFILE, 1)
NVDRS_APPLICATION_VER = _ver(NVDRS_APPLICATION, 4)
NVDRS_SETTING_VER = _ver(NVDRS_SETTING, 1)

DRS_IDS = {
    "NvAPI_Initialize": 0x0150E828,
    "NvAPI_DRS_CreateSession": 0x0694D52E,
    "NvAPI_DRS_DestroySession": 0xDAD9CFF8,
    "NvAPI_DRS_LoadSettings": 0x375DBD6B,
    "NvAPI_DRS_SaveSettings": 0xFCBC7E14,
    "NvAPI_DRS_CreateProfile": 0xCC176068,
    "NvAPI_DRS_GetProfileInfo": 0x61CD6FD6,
    "NvAPI_DRS_FindProfileByName": 0x7E4A9A0B,
    "NvAPI_DRS_CreateApplication": 0x4347A9DE,
    "NvAPI_DRS_GetApplicationInfo": 0xED1F8C69,
    "NvAPI_DRS_EnumApplications": 0x7FA2173A,
    "NvAPI_DRS_FindApplicationByName": 0xEEE566B2,
    "NvAPI_DRS_SetSetting": (0x8A2CF5F5, 0x577DD202),
    "NvAPI_DRS_GetSetting": (0xEA99498D, 0x73BF8338),
    "NvAPI_DRS_GetSettingNameFromId": (0x1EB13791, 0xD61CBE6E),
}
# The driver exposes two generations of the DRS entry points.  The legacy ids
# (second tuple item) reject "NVCPL-only" settings such as the CUDA sysmem
# fallback policy with NVAPI_SETTING_NOT_FOUND (-160).  The newer ids (first
# tuple item, the ones nvidiaProfileInspector 3.x prefers) take an extra
# reserved argument per call and accept them.

SETTING_ID = 0x10ECECC9                  # CUDA - Sysmem Fallback Policy
SETTING_VALUE_NO_FALLBACK = 1
DEFAULT_PROFILE = "Tensor64 no-spill"
DEFAULT_APPS = ["llama-server.exe", "python.exe"]


def selftest():
    exp = {
        "NVDRS_SETTING": (12320, {"settingId": 4100, "settingType": 4104,
                                  "settingLocation": 4108, "isCurrentPredefined": 4112,
                                  "isPredefinedValid": 4116, "predefinedValue": 4120,
                                  "currentValue": 8220}),
        "NVDRS_APPLICATION": (20492, {"appName": 8, "userFriendlyName": 4104,
                                      "launcher": 8200, "fileInFolder": 12296,
                                      "flags": 16392, "commandLine": 16396}),
        "NVDRS_PROFILE": (4116, {"profileName": 4, "gpuSupport": 4100}),
    }
    types = {"NVDRS_SETTING": NVDRS_SETTING, "NVDRS_APPLICATION": NVDRS_APPLICATION,
             "NVDRS_PROFILE": NVDRS_PROFILE}
    for name, (size, offsets) in exp.items():
        t = types[name]
        assert ctypes.sizeof(t) == size, "%s sizeof %d != %d" % (name, ctypes.sizeof(t), size)
        for field, off in offsets.items():
            got = getattr(t, field).offset
            assert got == off, "%s.%s offset %d != %d" % (name, field, got, off)
    assert NVDRS_SETTING_VER == 0x00013020, hex(NVDRS_SETTING_VER)
    assert NVDRS_APPLICATION_VER == 0x0004500C, hex(NVDRS_APPLICATION_VER)
    assert NVDRS_PROFILE_VER == 0x00011014, hex(NVDRS_PROFILE_VER)
    assert ustr(uni("a\u0100")) == "a\u0100"
    full = (ctypes.c_uint16 * 2)(0x0100, 0x0100)
    assert ustr(full) == "\u0100\u0100"
    print("selftest ok: setting=%d app=%d profile=%d"
          % (ctypes.sizeof(NVDRS_SETTING), ctypes.sizeof(NVDRS_APPLICATION),
             ctypes.sizeof(NVDRS_PROFILE)))
    return 0


def uni(text):
    buf = (ctypes.c_uint16 * NVAPI_UNICODE_STRING_MAX)()
    data = text.encode("utf-16-le")
    if len(data) > (NVAPI_UNICODE_STRING_MAX - 1) * 2:
        raise ValueError("string too long for NVAPI_UnicodeString: %r" % text)
    ctypes.memmove(ctypes.addressof(buf), data, len(data))
    buf[len(data) // 2] = 0
    return buf


def ustr(buf):
    raw = bytes(buf)
    end = raw.find(b"\x00\x00")
    while end >= 0 and end % 2:
        end = raw.find(b"\x00\x00", end + 1)
    return raw[: end if end >= 0 else len(raw)].decode("utf-16-le", "replace")


def union_u32(setting, field, value=None):
    off = getattr(NVDRS_SETTING, field).offset
    addr = ctypes.addressof(setting) + off
    if value is None:
        return U32.from_address(addr).value
    U32.from_address(addr).value = value


class Nvapi:
    def __init__(self, dll_name="nvapi64.dll"):
        self.dll = ctypes.WinDLL(dll_name)
        self.dll.nvapi_QueryInterface.restype = ctypes.c_void_p
        self.dll.nvapi_QueryInterface.argtypes = [U32]
        self.cache = {}

    def fn(self, name, argtypes):
        if name not in self.cache:
            ids = DRS_IDS[name]
            ids = ids if isinstance(ids, tuple) else (ids,)
            addr = 0
            for i in ids:
                addr = self.dll.nvapi_QueryInterface(i)
                if addr:
                    break
            if not addr:
                raise RuntimeError("nvapi_QueryInterface(%s) returned NULL" % name)
            self.cache[name] = ctypes.WINFUNCTYPE(ctypes.c_int, *argtypes)(addr)
        return self.cache[name]

    def _addr(self, *ids):
        for i in ids:
            addr = self.dll.nvapi_QueryInterface(i)
            if addr:
                return addr
        return 0

    # typed wrappers
    def initialize(self):
        return self.fn("NvAPI_Initialize", [])()
    def create_session(self):
        self._create = self.fn("NvAPI_DRS_CreateSession", [ctypes.POINTER(ctypes.c_void_p)])
        h = ctypes.c_void_p()
        st = self._create(ctypes.byref(h))
        return st, h
    def destroy_session(self, h):
        return self.fn("NvAPI_DRS_DestroySession", [ctypes.c_void_p])(h)
    def load(self, h):
        return self.fn("NvAPI_DRS_LoadSettings", [ctypes.c_void_p])(h)
    def save(self, h):
        return self.fn("NvAPI_DRS_SaveSettings", [ctypes.c_void_p])(h)
    def find_profile(self, h, name):
        self._findprof = self.fn("NvAPI_DRS_FindProfileByName",
                                 [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
                                  ctypes.POINTER(ctypes.c_void_p)])
        ph = ctypes.c_void_p()
        st = self._findprof(h, uni(name), ctypes.byref(ph))
        return st, ph
    def create_profile(self, h, prof):
        self._createprof = self.fn("NvAPI_DRS_CreateProfile",
                                   [ctypes.c_void_p, ctypes.POINTER(NVDRS_PROFILE),
                                    ctypes.POINTER(ctypes.c_void_p)])
        ph = ctypes.c_void_p()
        st = self._createprof(h, ctypes.byref(prof), ctypes.byref(ph))
        return st, ph
    def profile_info(self, h, ph):
        info = NVDRS_PROFILE()
        info.version = NVDRS_PROFILE_VER
        st = self.fn("NvAPI_DRS_GetProfileInfo",
                     [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(NVDRS_PROFILE)])(h, ph, ctypes.byref(info))
        return st, info
    def find_app(self, h, name):
        self._findapp = self.fn("NvAPI_DRS_FindApplicationByName",
                                [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
                                 ctypes.POINTER(ctypes.c_void_p),
                                 ctypes.POINTER(NVDRS_APPLICATION)])
        app = NVDRS_APPLICATION()
        app.version = NVDRS_APPLICATION_VER
        owner = ctypes.c_void_p()
        st = self._findapp(h, uni(name), ctypes.byref(owner), ctypes.byref(app))
        return st, owner, app
    def create_app(self, h, ph, name):
        app = NVDRS_APPLICATION()
        app.version = NVDRS_APPLICATION_VER
        app.appName = uni(name)
        app.userFriendlyName = uni(name)
        self._createapp = self.fn("NvAPI_DRS_CreateApplication",
                                  [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.POINTER(NVDRS_APPLICATION)])
        return self._createapp(h, ph, ctypes.byref(app))
    def enum_apps(self, h, ph, max_apps=200):
        arr = (NVDRS_APPLICATION * max_apps)()
        for app in arr:
            app.version = NVDRS_APPLICATION_VER
        count = U32(max_apps)
        self._enumapp = self.fn("NvAPI_DRS_EnumApplications",
                                [ctypes.c_void_p, ctypes.c_void_p, U32,
                                 ctypes.POINTER(U32), ctypes.POINTER(NVDRS_APPLICATION)])
        st = self._enumapp(h, ph, 0, ctypes.byref(count), arr)
        if st != 0:
            return st, []
        return st, [ustr(a.appName) for a in arr[: min(count.value, max_apps)]]
    def set_setting(self, h, ph, setting):
        addr = self._addr(0x8A2CF5F5)
        if addr:
            f = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.POINTER(NVDRS_SETTING), U32, U32)(addr)
            return f(h, ph, ctypes.byref(setting), 0, 0)
        return self.fn("NvAPI_DRS_SetSetting",
                       [ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.POINTER(NVDRS_SETTING)])(h, ph, ctypes.byref(setting))

    def get_setting(self, h, ph, setting_id):
        s = NVDRS_SETTING()
        s.version = NVDRS_SETTING_VER
        addr = self._addr(0xEA99498D)
        if addr:
            flag = U32(0)
            f = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, U32,
                                   ctypes.POINTER(NVDRS_SETTING), ctypes.POINTER(U32))(addr)
            st = f(h, ph, setting_id, ctypes.byref(s), ctypes.byref(flag))
            return st, s
        st = self.fn("NvAPI_DRS_GetSetting",
                     [ctypes.c_void_p, ctypes.c_void_p, U32,
                      ctypes.POINTER(NVDRS_SETTING)])(h, ph, setting_id, ctypes.byref(s))
        return st, s

    def setting_name(self, setting_id):
        buf = (ctypes.c_uint16 * NVAPI_UNICODE_STRING_MAX)()
        st = self.fn("NvAPI_DRS_GetSettingNameFromId",
                     [U32, ctypes.POINTER(ctypes.c_uint16)])(setting_id, buf)
        return st, ustr(buf)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", default=DEFAULT_PROFILE)
    ap.add_argument("--apps", nargs="*", default=DEFAULT_APPS)
    ap.add_argument("--setting-id", type=lambda s: int(s, 0), default=SETTING_ID)
    ap.add_argument("--value", type=lambda s: int(s, 0), default=SETTING_VALUE_NO_FALLBACK)
    ap.add_argument("--check", action="store_true", help="read back only, do not write")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if platform.system() != "Windows":
        print("NVAPI runs on Windows only (use --selftest elsewhere)", file=sys.stderr)
        return 2

    nv = Nvapi()
    st = nv.initialize()
    if st != 0:
        print("NvAPI_Initialize failed: %d" % st, file=sys.stderr)
        return 1

    st, session = nv.create_session()
    if st != 0:
        print("NvAPI_DRS_CreateSession failed: %d" % st, file=sys.stderr)
        return 1
    try:
        st = nv.load(session)
        if st != 0:
            print("NvAPI_DRS_LoadSettings failed: %d" % st, file=sys.stderr)
            return 1

        st, hprofile = nv.find_profile(session, args.profile)
        if st != 0:
            if args.check:
                print("profile %r: not found (%d)" % (args.profile, st), file=sys.stderr)
                return 1
            prof = NVDRS_PROFILE()
            prof.version = NVDRS_PROFILE_VER
            prof.profileName = uni(args.profile)
            st, hprofile = nv.create_profile(session, prof)
            if st != 0:
                print("create profile %r failed: %d" % (args.profile, st), file=sys.stderr)
                return 1
            print("profile %r: created" % args.profile)
        else:
            print("profile %r: exists" % args.profile)

        skipped = []
        if not args.check:
            for app_name in args.apps:
                st, owner, _ = nv.find_app(session, app_name)
                if st == 0:
                    if owner.value != hprofile.value and owner.value:
                        st2, info = nv.profile_info(session, owner)
                        owner_name = ustr(info.profileName) if st2 == 0 else "?"
                        skipped.append(app_name)
                        print("app %s: skipped, already bound to another profile %r"
                              % (app_name, owner_name))
                    else:
                        print("app %s: already in %r" % (app_name, args.profile))
                else:
                    st2 = nv.create_app(session, hprofile, app_name)
                    if st2 != 0:
                        print("app %s: create failed: %d (lookup said %d)"
                              % (app_name, st2, st), file=sys.stderr)
                    else:
                        print("app %s: added" % app_name)

        if not args.check:
            setting = NVDRS_SETTING()
            setting.version = NVDRS_SETTING_VER
            setting.settingId = args.setting_id
            setting.settingType = NVDRS_DWORD_TYPE
            setting.settingLocation = NVDRS_CURRENT_PROFILE_LOCATION
            setting.isCurrentPredefined = 0
            setting.isPredefinedValid = 0
            union_u32(setting, "currentValue", args.value)
            st = nv.set_setting(session, hprofile, setting)
            if st != 0:
                print("SetSetting 0x%08X failed: %d (driver may not know this id)"
                      % (args.setting_id, st), file=sys.stderr)
                return 1
            st = nv.save(session)
            if st != 0:
                print("SaveSettings failed: %d" % st, file=sys.stderr)
                return 1
            print("saved")

        st, s = nv.get_setting(session, hprofile, args.setting_id)
        stn, name = nv.setting_name(args.setting_id)
        if st != 0:
            print("read-back GetSetting 0x%08X failed: %d" % (args.setting_id, st))
            return 1
        value = union_u32(s, "currentValue")
        st2, apps = nv.enum_apps(session, hprofile)
        print("read-back: id=0x%08X name=%r current=%d type=%d location=%d predefined=%d"
              % (s.settingId, name, value, s.settingType, s.settingLocation,
                 s.isCurrentPredefined))
        print("profile apps (%d): %s" % (len(apps) if st2 == 0 else -1, ", ".join(apps)))
        if value != args.value:
            print("FAIL: current value %d != %d" % (value, args.value), file=sys.stderr)
            return 1
        if skipped:
            print("skipped apps: %s" % ", ".join(skipped))
        print("OK: %r / 0x%08X = %d" % (args.profile, args.setting_id, value))
        return 0
    finally:
        nv.destroy_session(session)


if __name__ == "__main__":
    sys.exit(main())
