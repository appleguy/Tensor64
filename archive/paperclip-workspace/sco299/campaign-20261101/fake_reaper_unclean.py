"""UNCLEAN, offline-only model for campaign recovery; no real provider client."""
from campaign_guard_unclean import Uncertain, inventory_ids, expired_ids

class OfflineReaper:
    def __init__(self, journal_states, provider):
        self.states = journal_states
        self.provider = provider
        self.events = []

    def tick(self, now):
        # Validate *all* intents before mutating anything. A lost create response
        # may still produce a late pod; never infer identity from a name.
        try:
            targets = expired_ids(self.states, now)
            status, response = self.provider.pods()
            present = inventory_ids(status, response, 'pods')
        except (Uncertain, TimeoutError):
            self.events.append('unresolved')
            return False
        for pid in sorted(targets & present):
            try:
                self.provider.delete_exact(pid)
            except TimeoutError:
                self.events.append('delete_unknown')
                return False
        try:
            status, response = self.provider.pods()
            remaining = inventory_ids(status, response, 'pods')
            status, response = self.provider.volumes()
            inventory_ids(status, response, 'networkVolumes')
        except (Uncertain, TimeoutError):
            self.events.append('verification_unknown')
            return False
        # No release implementation: volume ownership and create completion
        # cannot be proved by this model or by an empty point-in-time list.
        self.events.append('pods_present' if targets & remaining else 'pods_absent_release_unqualified')
        return False
