int main(void)
{
    unsigned runs = 0;
    for (unsigned k = 0; k < sizeof shapes/sizeof *shapes; ++k) {
        const shape p = shapes[k];
        fixture_kind = k;
        prepare_rows(p);
        if (!memcmp(act_rows[0],act_rows[1],p.slabs*sizeof(act4)) ||
            !memcmp(expected_rows[0],expected_rows[1],p.rows*sizeof(float)))
            return 1;
        for (unsigned reuse = 0; reuse < 2; ++reuse) {
            schedule sc = plan(p,reuse);
            if (!plan_valid(p,reuse,&sc))
                return 2;
            schedule wrong = sc;
            wrong.steps[0].load_activation = 0;
            if (plan_valid(p,reuse,&wrong))
                return 3;
            for (fixture_row = 0; fixture_row < 2; ++fixture_row)
                poison();
            for (unsigned i = 0; i < sc.launches; ++i) {
                const launch_step *s = &sc.steps[i];
                fixture_row = s->row;
                model_tile(p,s->tile);
                reduce_step(p,s);
            }
            for (fixture_row = 0; fixture_row < 2; ++fixture_row) {
                const checks c = verify(p);
                if (c.raw || c.logits || c.guards)
                    return 4;
            }
            if (activation_ptr(sc.steps[0].activation) != &act_rows[0][0] ||
                activation_dm[0] == activation_dm[1] || weight_dm[0] == weight_dm[1] ||
                output_dm[0] == output_dm[1])
                return 5;
            ++runs;
        }
    }
    printf("V6M,HOST,runs=%u,ok=1\n",runs);
    return 0;
}
