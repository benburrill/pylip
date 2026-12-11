import pylip
from pylip.context import ctx
import numpy as np
import time

def profile(field):
    buf = pylip.LIPBuffer(field.shape[1], field.shape[0])
    query = ctx.query(time=True)

    start = time.perf_counter_ns()
    buf.write_field(field)
    with query:
        buf.integrate()
    result = buf.read_result()
    end = time.perf_counter_ns()

    return query.elapsed, end - start

if __name__ == "__main__":
    trials = 50
    width = 1025
    height = width

    sum_lip_time = 0
    sum_total_time = 0

    for n in range(1, trials + 1):
        lip_time, total_time = profile(np.random.random((height, width, 2)))
        sum_lip_time += lip_time
        sum_total_time += total_time

        print(f"{n}: LIP integration took {lip_time/1e6:.2f} ms / {total_time/1e6:.2f} ms "
              f"of total time for round trip ({100.*lip_time/total_time:.2f}%)")

    print(f"Average: {sum_lip_time/1e6/trials:.2f} ms / {sum_total_time/1e6/trials:.2f} ms "
          f"({100. * sum_lip_time / sum_total_time:.2f}%)")
