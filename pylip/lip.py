import numpy as np

from .context import ctx
from . import shaders

import itertools as it


def integrate(field):
    """
    Run LIP integration on vector field
    The vector field is a numpy array of shape (H, W, 2)
    Returns potential as numpy array of shape (H, W)

    This will create a new LIPBuffer each time.  For performance, you
    may want to use the LIPBuffer methods directly.
    """
    buf = LIPBuffer(field.shape[1], field.shape[0])
    buf.write_field(field)
    buf.integrate()
    return buf.read_result()


class LIPBuffer:
    def __init__(self, width, height):
        if width < 2 or height < 2:
            raise ValueError("Must be at least 2x2")
        self.width = width
        self.height = height
        self.t_field = ctx.texture((self.width, self.height), components=2, dtype="f4")
        self.t_result = ctx.texture((self.width, self.height), components=1, dtype="f4")
        self.layers = []
        while True:
            self.layers.append(ctx.texture((width, height), data=b'\0'*(4*2*width*height), components=2, dtype="f4"))
            if width <= 2 and height <= 2:
                break
            width = width // 2 + 1
            height = height // 2 + 1

    # TODO: support moderngl buffers to allow stuff to remain on the GPU

    def write_field(self, field):
        """Upload vector field numpy array from RAM to GPU"""
        if field.shape != (self.height, self.width, 2):
            raise ValueError("Field shape does not match buffer size")
        self.t_field.write(field.astype("f4").tobytes())

    def read_result(self):
        """
        Download the result of LIP integration from GPU to RAM
        as numpy array of floats.
        This returns whatever data is stored in the buffer, it does not
        perform the actual algorithm.
        """
        return np.frombuffer(self.t_result.read(), dtype="f4").reshape(self.height, self.width)

    def integrate(self):
        self.t_field.bind_to_image(0, write=False)
        self.layers[0].bind_to_image(1)
        shaders.init_lip["u_field"].value = 0
        shaders.init_lip["u_lipOut"].value = 1
        shaders.init_lip.run((self.t_field.width + 5)//6, (self.t_field.height+5)//6)
        ctx.memory_barrier(ctx.SHADER_IMAGE_ACCESS_BARRIER_BIT)

        pb = 0
        for prev, cur in it.pairwise(self.layers):
            # This redundant bind was needed for picoputt with OpenGL on
            # AMD, but seems to be fine to remove with moderngl on AMD.
            # It would be interesting to investigate why.
            # For now, I'm keeping it just in case.
            prev.bind_to_image(1 + pb)
            cur.bind_to_image(2 - pb)
            shaders.build_lip["u_lipIn"].value = 1 + pb
            shaders.build_lip["u_lipOut"].value = 2 - pb
            shaders.build_lip.run((prev.width + 11)//12, (prev.height + 11)//12)
            ctx.memory_barrier(ctx.SHADER_IMAGE_ACCESS_BARRIER_BIT)
            pb = 1 - pb

        lip_bind = 1 + pb
        pot_bind = 2 - pb
        self.layers[-1].bind_to_image(lip_bind)
        self.t_result.bind_to_image(pot_bind)
        shaders.lip_kiss["u_lipIn"].value = lip_bind
        shaders.lip_kiss["u_potOut"].value = pot_bind
        shaders.lip_kiss.run()
        ctx.memory_barrier(ctx.SHADER_IMAGE_ACCESS_BARRIER_BIT)


        # for prev, cur in it.pairwise(reversed(self.layers)):
        for i in range(len(self.layers) - 2, -1, -1):
            prev = self.layers[i + 1]
            cur = self.layers[i]
            cur.bind_to_image(lip_bind)

            scale = 1 << i

            nx = (cur.width - 1)//2
            ny = prev.height
            if nx > 0:
                shaders.integrate_lip_x["u_lipIn"].value = lip_bind
                shaders.integrate_lip_x["u_potOut"].value = pot_bind
                shaders.integrate_lip_x["u_scale"].value = scale
                shaders.integrate_lip_x.run((nx + 7)//8, (ny + 7)//8)
                ctx.memory_barrier(ctx.SHADER_IMAGE_ACCESS_BARRIER_BIT)

            nx = cur.width
            ny = (cur.height - 1)//2
            if ny > 0:
                shaders.integrate_lip_y["u_lipIn"].value = lip_bind
                shaders.integrate_lip_y["u_potOut"].value = pot_bind
                shaders.integrate_lip_y["u_scale"].value = scale
                shaders.integrate_lip_y.run((nx + 7)//8, (ny + 7)//8)
                ctx.memory_barrier(ctx.SHADER_IMAGE_ACCESS_BARRIER_BIT)

        ctx.memory_barrier(ctx.TEXTURE_FETCH_BARRIER_BIT)
