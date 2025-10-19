import warp as wp
import time
import numpy as np

seed = 10


@wp.kernel
def generate_random_aabb(
    world_bound: wp.vec3f, output_aabb_arr: wp.array2d(dtype=wp.vec3f)
):
    tid = wp.tid()
    rng = wp.rand_init(wp.int32(seed + tid))

    pos = 2.0 * wp.cw_mul((wp.vec3f(0.5, 0.5, 0.5) - wp.sample_unit_cube(rng)), world_bound)

    mini = wp.vec3f(0.0)
    maxi = wp.vec3f(0.0)

    mini.x = wp.randf(rng)
    mini.y = wp.randf(rng)
    mini.z = wp.randf(rng)
    maxi.x = wp.randf(rng)
    maxi.y = wp.randf(rng)
    maxi.z = wp.randf(rng)

    lower = wp.min(mini, maxi)
    upper = wp.max(mini, maxi)

    output_aabb_arr[tid, 0] = lower + pos
    output_aabb_arr[tid, 1] = upper + pos

@wp.func
def collide_aabb(
    lo1: wp.vec3f,
    hi1: wp.vec3f,
    lo2: wp.vec3f,
    hi2: wp.vec3f
) -> wp.bool:

    return not (lo1.x > hi2.x or
        lo1.y > hi2.y or
        lo1.z > hi2.z or
        lo2.x > hi1.x or
        lo2.y > hi1.y or
        lo2.z > hi1.z)

@wp.kernel
def collide_slow(
    aabb_arr: wp.array2d(dtype=wp.vec3f),
    out_collisions: wp.array(dtype=wp.vec2i),
    mut_collision_arr_idx: wp.array(dtype=wp.int32)
):
    '''
    Slowest way to run the collision. Each AABB get's it's own thread and checks if it
    collides with all the other AABB.

    Uses atomic to index into an array for collisions
    '''
    aabb_idx = wp.tid()
    N = aabb_arr.shape[0]

    lo = aabb_arr[aabb_idx, 0]
    hi = aabb_arr[aabb_idx, 1]
    for i in range(aabb_idx + 1, N):
        if collide_aabb(lo, hi, aabb_arr[i, 0], aabb_arr[i, 1]):
            cidx = wp.atomic_add(mut_collision_arr_idx, 0, 1)

            if i < out_collisions.shape[0]:
                out_collisions[cidx] = wp.vec2i(aabb_idx, i)

@wp.kernel
def collide_thread_specific_collisions(
    aabb_arr: wp.array2d(dtype=wp.vec3f),
    index_offset_arr: wp.array(dtype=wp.int64), # determines given a tid, what's the source and target objects
    out_collisions: wp.array(dtype=wp.vec2i),
    mut_collision_arr_idx: wp.array(dtype=wp.int32)
):
    tid = wp.tid()
    num_aabb = aabb_arr.shape[0]
    for i in range(num_aabb - 1):
        if tid < index_offset_arr[i]:
            break

    j = wp.int32(index_offset_arr[i] - wp.int64(tid)) + i

    if collide_aabb(
        aabb_arr[i, 0], aabb_arr[i, 1],
        aabb_arr[j, 0], aabb_arr[j, 1]
    ):
        cidx = wp.atomic_add(mut_collision_arr_idx, 0, 1)
        out_collisions[cidx] = wp.vec2i(i, j)


def main():
    num_aabb = 2000

    aabb = wp.zeros(shape=(num_aabb, 2), dtype=wp.vec3f)
    world_bound = wp.vec3f(20, 20, 20)

    start_time =  time.perf_counter()
    wp.launch(generate_random_aabb, dim=num_aabb, inputs=[world_bound], outputs=[aabb])

    end_time = time.perf_counter()
    print(f"Total time {(end_time - start_time):.6f}")

    collisions = wp.zeros(shape=10000, dtype=wp.vec2i)
    collisions_size = wp.zeros(shape=1, dtype=wp.int32)

    # Used to map the TID to the bounding boxes that each one will test
    index_offset_size = np.zeros(num_aabb - 1, dtype=np.int64)
    index_offset_size[0] = num_aabb - 1
    for i in range(1, num_aabb - 1):
        index_offset_size[i] = index_offset_size[i - 1] + (num_aabb - i - 1)
    index_offset_size_arr = wp.array(index_offset_size, dtype=wp.int64)

    start_time = time.perf_counter()
    # wp.launch(collide_slow, dim=num_aabb, inputs=[aabb], outputs=[collisions, collisions_size])
    size = int(index_offset_size[-1])
    wp.launch(collide_thread_specific_collisions, dim=size, inputs=[aabb, index_offset_size_arr], outputs=[collisions, collisions_size])
    end_time = time.perf_counter()
    print(f"Total time {(end_time - start_time):.6f}")

    print(collisions_size)


main()
