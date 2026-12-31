"""The full-memory build with one queued reader per wave. Same arguments as
packed_retention_build.py, which does everything else."""
import joint_guest_build as guest
import joint_wave_v8
import packed_retention_build


def main():
    original = guest.build.build

    def build(*, adapt, **kwargs):
        return original(adapt=lambda unit, data: joint_wave_v8.apply(unit, adapt(unit, data)), **kwargs)

    guest.build.build = build
    try:
        packed_retention_build.main()
    finally:
        guest.build.build = original


if __name__ == "__main__":
    main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
