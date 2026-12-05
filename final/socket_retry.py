"""Bounded retries after other sockets, using only post-failure observations."""


class DeferredRetries:
    def __init__(self):
        self.failures = {}
        self.pending = {}
        self.blocked = set()

    def defer(self, name, released_at):
        count = self.failures.get(name, 0) + 1
        self.failures[name] = count
        self.blocked.add(name)
        if count == 1:
            self.pending[name] = released_at
        else:
            self.pending.pop(name, None)
        return count == 1

    def fresh(self, name, observed_at):
        return observed_at.get(name, float('-inf')) > self.pending[name]

    def release(self, observed_at, available, placed):
        ready = [name for name in self.pending
                 if name in available and name not in placed and self.fresh(name, observed_at)]
        self.blocked.difference_update(ready)
        self.pending.clear()
        return ready
