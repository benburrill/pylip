from .context import ctx

init_lip = ctx.compute_shader("""
#version 430
// Builds the first layer of the lip from the vector field

// Using blocks of size 6, with boundary of 1 (for total size of 8)
#define BLOCK_SIZE 6
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
shared vec2 direct[8][8];  // line integrals along direct path (ie rescaled discrete phase differences)

layout(rg32f) uniform image2D u_lipOut;
layout(rg32f) uniform image2D u_field;


void main() {
    ivec2 origin = BLOCK_SIZE * ivec2(gl_WorkGroupID.xy);
    ivec2 pos = origin + ivec2(gl_LocalInvocationID.xy) - 1;
    ivec2 clampedPos = clamp(pos, ivec2(0), imageSize(u_field) - 1);

    ivec2 lPos = ivec2(gl_LocalInvocationID.xy);

    direct[lPos.x][lPos.y] = imageLoad(u_field, clampedPos).xy;

    memoryBarrierShared();
    barrier();

    if (clamp(lPos, 1, BLOCK_SIZE) == lPos) {
        vec2 result = 0.5 * direct[lPos.x][lPos.y] + 0.25 * vec2(
            // top and bottom lobes
            direct[lPos.x][lPos.y + 1].x + direct[lPos.x][lPos.y].y     - direct[lPos.x + 1][lPos.y].y +
            direct[lPos.x][lPos.y - 1].x - direct[lPos.x][lPos.y - 1].y + direct[lPos.x + 1][lPos.y - 1].y,

            // right and left lobes
            direct[lPos.x + 1][lPos.y].y + direct[lPos.x][lPos.y].x     - direct[lPos.x][lPos.y + 1].x +
            direct[lPos.x - 1][lPos.y].y - direct[lPos.x - 1][lPos.y].x + direct[lPos.x - 1][lPos.y + 1].x
        );

        imageStore(u_lipOut, pos, vec4(result, 0., 1.));
    }
}
""")


build_lip = ctx.compute_shader("""
#version 430
// Builds the next layer of the line integral pyramid from the previous

// Using blocks of size 6, with boundary of 1 (for total size of 8)
#define BLOCK_SIZE 6
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
shared vec2 direct[8][8];  // line integrals along direct path

layout(rg32f) uniform image2D u_lipOut;
layout(rg32f) uniform image2D u_lipIn;

void main() {
    ivec2 prevSize = imageSize(u_lipIn);
    ivec2 origin = BLOCK_SIZE * ivec2(gl_WorkGroupID.xy);
    ivec2 lPos = ivec2(gl_LocalInvocationID.xy);
    ivec2 posOut = origin + lPos - 1;
    ivec2 posIn = 2 * posOut;
    ivec2 clampedPos = clamp(posIn, ivec2(0), prevSize - 1);

    direct[lPos.x][lPos.y] = (imageLoad(u_lipIn, clampedPos).xy + vec2(
        imageLoad(u_lipIn, clampedPos + ivec2(1, 0)).x,
        imageLoad(u_lipIn, clampedPos + ivec2(0, 1)).y
    )) * vec2(greaterThanEqual(posIn, ivec2(0)));

    memoryBarrierShared();
    barrier();

    if (clamp(lPos, 1, BLOCK_SIZE) == lPos && posIn == clampedPos) {
        // evenEnd matches with posIn if prevSize is even and posEnd is
        // the (next to) last position.
        ivec2 evenEnd = prevSize - 2;

        // Weights for top, bottom, left, and right lobes, respectively
        float wt = 0.25;
        float wb = 0.25;
        float wl = 0.25;
        float wr = 0.25;

        if (posIn.x == evenEnd.x) {
            wr *= 2.;  // -> 0.5
            wt = 0.;
            wb = 0.;
        }

        if (posIn.y == evenEnd.y) {
            wt *= 2.;  // -> 0.5 or 0.
            wl = 0.;
            wr = 0.;
        }

        vec2 result = (1. - vec2(wt + wb, wl + wr)) * direct[lPos.x][lPos.y] + vec2(
            // top and bottom lobes
            wt * (direct[lPos.x][lPos.y + 1].x + direct[lPos.x][lPos.y].y     - direct[lPos.x + 1][lPos.y].y) +
            wb * (direct[lPos.x][lPos.y - 1].x - direct[lPos.x][lPos.y - 1].y + direct[lPos.x + 1][lPos.y - 1].y),

            // right and left lobes
            wr * (direct[lPos.x + 1][lPos.y].y + direct[lPos.x][lPos.y].x     - direct[lPos.x][lPos.y + 1].x) +
            wl * (direct[lPos.x - 1][lPos.y].y - direct[lPos.x - 1][lPos.y].x + direct[lPos.x - 1][lPos.y + 1].x)
        );

        imageStore(u_lipOut, posOut, vec4(result, 0., 1.));

        if (posIn.x == evenEnd.x) {
            // We're now using wr to weight the LEFT lobe of rightResult
            // It was used previously to weight the right lobe of result

            // mix(x, y, a) = (1-a)*x + a*y
            float rightResult = mix(
                direct[lPos.x + 1][lPos.y].y,
                result.y - direct[lPos.x][lPos.y].x + direct[lPos.x][lPos.y + 1].x,
                wr
            );

            imageStore(u_lipOut, posOut + ivec2(1, 0), vec4(0., rightResult, 0., 1.));
        }

        if (posIn.y == evenEnd.y) {
            // As above, we're using wt to weight bottom lobe now

            float topResult = mix(
                direct[lPos.x][lPos.y + 1].x,
                result.x - direct[lPos.x][lPos.y].y + direct[lPos.x + 1][lPos.y].y,
                wt
            );

            imageStore(u_lipOut, posOut + ivec2(0, 1), vec4(topResult, 0., 0., 1.));
        }
    }
}
""")


lip_kiss = ctx.compute_shader("""
#version 430
// Intermediate stage of LIP integration, dispatched with 1 workgroup

layout(local_size_x = 2, local_size_y = 2, local_size_z = 1) in;

layout(r32f) uniform image2D u_potOut;
layout(rg32f) uniform image2D u_lipIn;

void main() {
    ivec2 towards = 2 * ivec2(gl_LocalInvocationID.xy) - 1;
    float base = imageLoad(u_lipIn, ivec2(0, gl_LocalInvocationID.y)).x;
    float edge = imageLoad(u_lipIn, ivec2(0, 0)).y + imageLoad(u_lipIn, ivec2(1, 0)).y;

    float result = towards.x * 0.5 * base + towards.y * 0.25 * edge;
    imageStore(
        u_potOut, (imageSize(u_potOut) - 1) * ivec2(gl_LocalInvocationID.xy),
        vec4(result, 0., 0., 1.)
    );
}
""")


integrate_lip_x = ctx.compute_shader("""
#version 430

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(r32f) uniform image2D u_potOut;
layout(rg32f) uniform image2D u_lipIn;
uniform int u_scale;

void main() {
    ivec2 potSize = imageSize(u_potOut);
    ivec2 layerSize = imageSize(u_lipIn);

    int il = 2 * int(gl_GlobalInvocationID.x);
    int iy = 2 * int(gl_GlobalInvocationID.y);

    if (il < layerSize.x - 2 && iy <= layerSize.y) {
        iy = min(iy, layerSize.y - 1);

        int ir = il + 1;
        int x = ir * u_scale;
        int y = min(iy * u_scale, potSize.y - 1);

        float diffLeft = imageLoad(u_lipIn, ivec2(il, iy)).x;
        float diffRight = imageLoad(u_lipIn, ivec2(ir, iy)).x;

        float potLeft = imageLoad(u_potOut, ivec2(x - u_scale, y)).r;
        float potRight = imageLoad(u_potOut, ivec2(min(x + u_scale, potSize.x - 1), y)).r;

        float result = 0.5 * (potLeft + diffLeft) + 0.5 * (potRight - diffRight);
        imageStore(u_potOut, ivec2(x, y), vec4(result, 0., 0., 1.));
    }
}
""")


integrate_lip_y = ctx.compute_shader("""
#version 430

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(r32f) uniform image2D u_potOut;
layout(rg32f) uniform image2D u_lipIn;
uniform int u_scale;

void main() {
    ivec2 potSize = imageSize(u_potOut);
    ivec2 layerSize = imageSize(u_lipIn);

    int ix = int(gl_GlobalInvocationID.x);
    int ib = 2 * int(gl_GlobalInvocationID.y);

    // ix < layerSize.x shouldn't be necessary for integrate_lip_y
    // It's included mostly to be analogous with integrate_lip_x
    if (ib < layerSize.y - 2 && ix < layerSize.x) {
        int it = ib + 1;
        int x = min(ix * u_scale, potSize.x - 1);
        int y = it * u_scale;

        float diffBot = imageLoad(u_lipIn, ivec2(ix, ib)).y;
        float diffTop = imageLoad(u_lipIn, ivec2(ix, it)).y;

        float potBot = imageLoad(u_potOut, ivec2(x, y - u_scale)).r;
        float potTop = imageLoad(u_potOut, ivec2(x, min(y + u_scale, potSize.y - 1))).r;

        float result = 0.5 * (potBot + diffBot) + 0.5 * (potTop - diffTop);
        imageStore(u_potOut, ivec2(x, y), vec4(result, 0., 0., 1.));
    }
}
""")
