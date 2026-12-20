import heapq
import itertools

# Convert urgency words to numbers so they can be compared.
URGENCY_RANK = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}


class PriorityQueue:
    """Python's heapq always returns the SMALLEST item first.
    We store NEGATIVE numbers so that the most urgent item looks the smallest."""

    def __init__(self):
        self._heap = []                        # the heap itself
        self._counter = itertools.count()      # 0, 1, 2, ... (arrival order)

    def add(self, incident):
        """Add one incident (a dictionary with 'urgency' and 'urgency_confidence')."""
        score = (
            -URGENCY_RANK[incident["urgency"]],
            -incident["urgency_confidence"],
            next(self._counter),               # tie-breaker, also stops dict comparison
        )
        heapq.heappush(self._heap, (score, incident))

    def pop(self):
        """Remove and return the most urgent incident."""
        return heapq.heappop(self._heap)[1]

    def __len__(self):
        return len(self._heap)


def rank_incidents(incidents):
    """Put all incidents in a queue and return them ordered from most to least urgent."""
    queue = PriorityQueue()
    for incident in incidents:
        queue.add(incident)
    ordered = []
    while len(queue) > 0:
        ordered.append(queue.pop())
    return ordered
