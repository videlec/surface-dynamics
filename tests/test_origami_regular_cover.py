#*****************************************************************************
#       Copyright (C) 2026 Vincent Delecroix <20100.delecroix@gmail.com>
#
#  Distributed under the terms of the GNU General Public License (GPL)
#  as published by the Free Software Foundation; either version 2 of
#  the License, or (at your option) any later version.
#                  https://www.gnu.org/licenses/
#*****************************************************************************
r"""
Conversion of the regular origamis to regular covers of the torus.
"""

import pytest

from sage.all import UniversalCyclotomicField
from sage.libs.gap.libgap import libgap

from surface_dynamics import Origami, origamis
from surface_dynamics.flat_surfaces.origamis.origami_database import build_lyapunov_exponents

TORUS = (1, 'real', 2, (1, 1), 0)
EMPTY = (1, 'real', 0, (0, 0), 0)


def rows(data):
    return [(int(row['dimension']), row['type'], int(row['multiplicity']),
             tuple(int(x) for x in row['signature']), int(row['zeros']))
            for row in data]


def torus():
    return Origami('(1)', '(1)')


def two_squares():
    return Origami('(1,2)', '(1,2)').normal_cover()


def escalator():
    return origamis.Escalator(4)


def heisenberg(p):
    r = libgap.eval('[[1,1,0],[0,1,0],[0,0,1]] * One(GF(%d))' % p)
    u = libgap.eval('[[1,0,0],[0,1,1],[0,0,1]] * One(GF(%d))' % p)
    return origamis.RegularOrigami(r, u)


def heisenberg3():
    return heisenberg(3)


def heisenberg5():
    return heisenberg(5)


# the rows of multiplicity zero are left out for the Heisenberg groups
ORIGAMIS = [
    (origamis.EierlegendeWollmilchsau, 'H_3(1^4)', True,
     [TORUS, EMPTY, EMPTY, EMPTY, (2, 'quaternionic', 2, (1, 1), 2)], 2),
    (torus, 'H_1(0)', True, [TORUS], 0),
    (two_squares, 'H_1(0^2)', True, [EMPTY, TORUS], 0),
    (escalator, 'H_3(1^4)', True,
     [TORUS, EMPTY, EMPTY, EMPTY, (2, 'real', 2, (1, 1), 0)], 0),
    (heisenberg3, 'H_10(2^9)', False,
     [TORUS, (3, 'complex', 3, (2, 1), 3)], 3),
    (heisenberg5, 'H_51(4^25)', False,
     [TORUS, (5, 'complex', 5, (4, 1), 15), (5, 'complex', 5, (3, 2), 5)], 20),
]


@pytest.mark.parametrize('build, stratum, all_rows, expected, zeros', ORIGAMIS)
def test_conversion(build, stratum, all_rows, expected, zeros):
    o = build()
    cover = o.as_regular_cover()
    assert str(cover.stratum()) == stratum
    assert cover.degree() == o.nb_squares()
    assert cover.genus() == o.genus()
    assert cover.group() == o.monodromy()
    data = cover.isotypic_hodge_data()
    assert rows(row for row in data if all_rows or row['multiplicity']) == expected
    assert cover.lyapunov_exponents_forced_zeros() == zeros


def test_order_of_the_generators():
    # the local monodromy is a counterclockwise turn around a corner of a
    # square, which fixes the member of the complex pair with p >= q
    UCF = UniversalCyclotomicField()
    o = heisenberg3()
    G = libgap(o.monodromy())
    c = o.r() * o.u() * ~o.r() * ~o.u()
    cover = o.as_regular_cover()
    monodromy, = cover.local_monodromies()
    assert G.IsConjugate(monodromy, c)
    assert not G.IsConjugate(monodromy, ~c)

    row, = [row for row in cover.isotypic_hodge_data() if row['dimension'] == 3]
    assert row['signature'] == (2, 1)
    assert UCF(row['character'](o.monodromy()(c))) == 3 * UCF.zeta(3)


def test_not_regular():
    with pytest.raises(ValueError, match='not regular'):
        Origami('(1,2)', '(1,3)').as_regular_cover()


def test_database_forced_zeros():
    data = build_lyapunov_exponents(origamis.EierlegendeWollmilchsau())
    assert data['L_exp_approx'] == [0, 0]
