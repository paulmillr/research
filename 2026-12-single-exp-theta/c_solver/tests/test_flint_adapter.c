#include "theta_solver.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <flint/fmpq_vec.h>

static double acb_max_diff_d(acb_srcptr a, acb_srcptr b, slong n, slong prec)
{
    acb_t diff;
    arb_t abs_d;
    acb_init(diff);
    arb_init(abs_d);
    double mx = 0.0;
    for (slong i = 0; i < n; i++) {
        acb_sub(diff, a + i, b + i, prec);
        acb_abs(abs_d, diff, prec);
        double v = arf_get_d(arb_midref(abs_d), ARF_RND_UP);
        if (v > mx) mx = v;
    }
    acb_clear(diff);
    arb_clear(abs_d);
    return mx;
}

static void run_case(
    const char *name,
    const theta_input_t *in,
    slong prec,
    double R2_pad)
{
    const slong s = in->s;
    const slong n_cosets = WORD(1) << s;

    /* Use zero da_z for direct sum -> theta_tilde_out is exact theta_tilde regardless of da offset!
     * Wait: theta_direct_sum_eval computes exp(-pi*da) * sum exp(-pi*((v-t)^t Y (v-t) - da) + ...)
     * = sum exp(-pi*(v-t)^t Y (v-t) + ...) = theta_tilde_a(z, Omega) identically for ANY da >= 0!
     * Passing da = 0 makes R2_lim = R2_pad directly!
     */
    fmpq *da_zero = _fmpq_vec_init(n_cosets);
    acb_ptr fl_tilde = _acb_vec_init(n_cosets);
    acb_ptr ds_tilde = _acb_vec_init(n_cosets);

    int rc1 = theta_flint_eval_modified(fl_tilde, NULL, in, prec);
    assert(rc1 == 0);
    int rc2 = theta_direct_sum_eval(NULL, ds_tilde, in, da_zero, R2_pad, prec);
    assert(rc2 == 0);

    double err = acb_max_diff_d(fl_tilde, ds_tilde, n_cosets, prec);
    printf("  [flint_adapter] %-28s (s=%ld, prec=%ld): max |flint - direct| = %.3e\n",
           name, s, prec, err);
    assert(err < 1e-25);

    /* Verify ball containment (direct sum has tail ~ exp(-pi*R2_pad) < 1e-40) */
    arb_t tail_err;
    arb_init(tail_err);
    arb_set_d(tail_err, 1e-25);
    for (slong a = 0; a < n_cosets; a++) {
        acb_t ds_ball;
        acb_init(ds_ball);
        acb_set(ds_ball, ds_tilde + a);
        acb_add_error_arb(ds_ball, tail_err);
        assert(acb_overlaps(fl_tilde + a, ds_ball));
        acb_clear(ds_ball);
    }
    arb_clear(tail_err);

    _acb_vec_clear(fl_tilde, n_cosets);
    _acb_vec_clear(ds_tilde, n_cosets);
    _fmpq_vec_clear(da_zero, n_cosets);
}

int main(void)
{
    printf("Phase 1: FLINT 3.6.0 acb_theta convention bridge & direct-sum tests\n");

    /* Case 1: s=2 non-diagonal X + non-diagonal Y, z=0 */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 0, 128);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 0), 1, 5);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), -1, 3);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), -1, 3);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 1), 2, 7);

        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 5, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 3, 10);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 3, 10);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 7, 4);

        run_case("s=2 generic z=0", &in, 160, 40.0);
        theta_input_clear(&in);
    }

    /* Case 2: s=2 complex shift z = u + i*w (tests asymmetric bit ordering a_0 != a_1!) */
    {
        theta_input_t in;
        theta_input_init(&in, 2, 1, 128);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 0), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 6);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 6);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 1), -1, 5);

        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 11, 10);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 19, 10);

        fmpq_set_si(in.u + 0, 3, 10);
        fmpq_set_si(in.u + 1, -1, 7);
        fmpq_set_si(in.w + 0, 2, 5);
        fmpq_set_si(in.w + 1, -3, 8);

        run_case("s=2 complex shift z=u+iw", &in, 160, 42.0);
        theta_input_clear(&in);
    }

    /* Case 3: s=3 asymmetric X, Y, z (verifies all 8 characteristics LSB->MSB mapping) */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 1, 128);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 0), 1, 7);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 1), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 0), 1, 4);
        fmpq_set_si(fmpq_mat_entry(in.X, 0, 2), -1, 5);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 0), -1, 5);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 1), -1, 3);
        fmpq_set_si(fmpq_mat_entry(in.X, 1, 2), 2, 9);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 1), 2, 9);
        fmpq_set_si(fmpq_mat_entry(in.X, 2, 2), 3, 8);

        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 0), 6, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 1), 1, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 0), 1, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 0, 2), -1, 10);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 0), -1, 10);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 1), 9, 5);
        fmpq_set_si(fmpq_mat_entry(in.Y, 1, 2), 3, 10);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 1), 3, 10);
        fmpq_set_si(fmpq_mat_entry(in.Y, 2, 2), 13, 5);

        fmpq_set_si(in.u + 0, 1, 6);
        fmpq_set_si(in.u + 1, -2, 5);
        fmpq_set_si(in.u + 2, 3, 11);
        fmpq_set_si(in.w + 0, 1, 4);
        fmpq_set_si(in.w + 1, 1, 3);
        fmpq_set_si(in.w + 2, -1, 5);

        run_case("s=3 asymmetric complex shift", &in, 160, 44.0);
        theta_input_clear(&in);
    }

    /* Case 4: s=3 Odd-characteristic killer z = (1/2, 0, 0) on I_3 */
    {
        theta_input_t in;
        theta_input_init(&in, 3, 1, 128);
        for (slong i = 0; i < 3; i++)
            fmpq_set_si(fmpq_mat_entry(in.Y, i, i), 1, 1);
        fmpq_set_si(in.u + 0, 1, 2);

        run_case("s=3 odd-char killer z=(1/2,0,0)", &in, 160, 40.0);
        theta_input_clear(&in);
    }

    flint_cleanup();
    printf("Phase 1 PASSED!\n");
    return 0;
}
