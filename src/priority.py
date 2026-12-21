import heapq
import itertools

URGENCY_RANK = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}


class PriorityQueue:
    # Negate urgency and confidence because heapq is a min-heap
    def __init__(self):
        self._heap = []
        self._counter = itertools.count()

    def add(self, incident):
        score = (
            -URGENCY_RANK[incident["urgency"]],
            -incident["urgency_confidence"],
            next(self._counter),
        )
        heapq.heappush(self._heap, (score, incident))

    def pop(self):
        return heapq.heappop(self._heap)[1]

    def __len__(self):
        return len(self._heap)


def rank_incidents(incidents):
    queue = PriorityQueue()
    for incident in incidents:
        queue.add(incident)
    ordered = []
    while len(queue) > 0:
        ordered.append(queue.pop())
    return ordered
