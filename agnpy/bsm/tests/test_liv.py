from astropy import units as u
from agnpy.bsm.liv import LIVdelay

class TestLIV:
    def test_injected_delay(self):
        liv = LIVdelay(lambda_liv=1000*u.s/u.TeV, n_liv=1)
        delay = liv.evaluate(1 * u.TeV)
        assert delay == 1000 * u.s
