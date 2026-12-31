"""Timing rule shared with the guest-reader replay for consecutive SD posts."""


def joins(previous_end_sector, previous_sectors, read_sector, sectors,
          posted_us, previous_done_us, lead_us):
    return (previous_end_sector == read_sector and min(previous_sectors, sectors) > 1
            and posted_us < previous_done_us - lead_us)
