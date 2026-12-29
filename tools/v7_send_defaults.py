"""What a V7 sender does when nothing is chosen.

One definition, read by both the command line (tools/v7_live.py send) and the
sender GUI (tools/v7_send_gui.py).  They differ in one thing, the profile each
starts with (GUI_DEFAULT_PROFILE); on the same profile, a sender started with no
other switches and a GUI nobody has touched hand the modem the same packets.
"""

DEFAULT_PROFILE = 'aspect-fold-500'

# What the sender window starts with. V8 for now, while it is being tried out;
# the command line stays on V7. Set it to DEFAULT_PROFILE to go back.
GUI_DEFAULT_PROFILE = 'v8-mono'

# Nested-fold modes ride on these wires and share their kernel settings.
NESTED_BASE_PROFILES = {'aspect-mono-nested': 'aspect-mono-500',
                        'stereo-nested': 'stereo-slices',
                        'adaptive-mono-nested': 'aspect-mono-500',
                        'adaptive-stereo-nested': 'stereo-slices'}

# Picture encode: straight from the source to the wire's DCT grid, with the
# luma re-fit.
SENDER_DEFAULTS = {
    'profile': DEFAULT_PROFILE,
    'dct_encode': True,
    'luma_adjust': True,
    # Direct DCT's pre-shrink averages light, not gamma-coded values.
    'linear_preshrink': True,
}

REFERENCE_KERNEL = 'reference'
PROFILE_DEFAULT_KERNELS = {
    'aspect-mono-500': 'viewer_solve',
    'aspect-fold-500': 'viewer_solve',
    # Scored through the live nested sender and receiver at a bilinear
    # display (docs/V7_NESTED_FOLD_ISSUES.md): the mono fold does best with
    # its base wire's kernel, the stereo fold with this one.  The stock
    # stereo-slices wire gains nothing from either and stays on the reference.
    'stereo-nested': 'upscale_precomp',
    'adaptive-mono-nested': 'reference',
    'adaptive-stereo-nested': 'reference',
}


def kernel_profiles(profile):
    """The names a kernel's settings are looked up under for ``profile``:
    the mode itself, then the wire a nested mode rides on."""
    if profile in NESTED_BASE_PROFILES:
        return (profile, NESTED_BASE_PROFILES[profile])
    return profile


def default_kernel_for_profile(profile):
    """Kernel enabled by default for the selected sender wire profile."""
    if profile in PROFILE_DEFAULT_KERNELS:
        return PROFILE_DEFAULT_KERNELS[profile]
    return PROFILE_DEFAULT_KERNELS.get(
        NESTED_BASE_PROFILES.get(profile, profile), REFERENCE_KERNEL)
