#*****************************************************************************
#       Copyright (C) 2026 Vincent Delecroix <20100.delecroix@gmail.com>
#
#  Distributed under the terms of the GNU General Public License (GPL)
#  as published by the Free Software Foundation; either version 2 of
#  the License, or (at your option) any later version.
#                  https://www.gnu.org/licenses/
#*****************************************************************************
r"""
Hodge data of the isotypic components of regular covers.
"""

import pytest

from sage.all import GF, MatrixGroup, QuaternionGroup, UniversalCyclotomicField, Zmod, matrix
from sage.libs.gap.libgap import libgap

from surface_dynamics import Stratum, iet

TORUS = (1, 'real', 2, (1, 1), 0)
EMPTY = (1, 'real', 0, (0, 0), 0)


def rows(data):
    return [(int(row['dimension']), row['type'], int(row['multiplicity']),
             tuple(int(x) for x in row['signature']), int(row['zeros']))
            for row in data]


def torus():
    return iet.Permutation('a b', 'b a')


def genus_two():
    return iet.Permutation('a b c d', 'd c b a')


def quaternion_over_torus():
    G = QuaternionGroup()
    a, b = G.gens()
    return torus().regular_cover(G, [b, a])


def complex_pair():
    p = iet.GeneralizedPermutation('e a a', 'b b c c d d e')
    return p.regular_cover(Zmod(3), [1, 2, 2, 2, 2])


def quaternion_over_genus_two():
    G = QuaternionGroup()
    a, b = G.gens()
    return genus_two().regular_cover(G, [a, b, a * b, G.one()])


def trivial_cover():
    return torus().regular_cover(Zmod(1), [0, 0])


def unramified_cover():
    return torus().regular_cover(Zmod(2), [1, 1])


def reduced_base():
    p = Stratum({2: 1, -1: 2}, k=2).permutation_representative()
    return p.regular_cover(Zmod(2), [1, 1, 1, 1])


def orientable_over_quadratic():
    p = iet.GeneralizedPermutation('a a b', 'b c c')
    return p.regular_cover(Zmod(4), [1, 2, 1])


def cyclic_pillowcase():
    p = iet.GeneralizedPermutation('c a a', 'b b c', alphabet='abc')
    return p.regular_cover(Zmod(6), [5, 3, 2])


def gap_group():
    X = libgap.SymmetricGroup(3)
    s, t = X.GeneratorsOfGroup()
    return genus_two().regular_cover(X, [s, t, X.One(), X.One()])


COVERS = [
    (quaternion_over_torus, 'H_3(1^4)', 3, True,
     [TORUS, EMPTY, EMPTY, EMPTY, (2, 'quaternionic', 2, (1, 1), 2)], 2),
    (complex_pair, 'Q_4(7, 1^5)', 4, False,
     [EMPTY, (1, 'complex', 4, (3, 1), 2)], 2),
    (quaternion_over_genus_two, 'H_11(5^4)', 11, True,
     [(1, 'real', 4, (2, 2), 0), TORUS, TORUS, TORUS,
      (2, 'quaternionic', 6, (3, 3), 2)], 2),
    (trivial_cover, 'H_1(0)', 1, True, [TORUS], 0),
    (unramified_cover, 'H_1(0^2)', 1, True, [TORUS, EMPTY], 0),
    (reduced_base, 'Q_2(2^2, 0^2)', 2, False, [TORUS, TORUS], 0),
    (orientable_over_quadratic, 'H_3(1^4)', 3, True,
     [EMPTY, (1, 'complex', 2, (2, 0), 2), TORUS], 2),
    (cyclic_pillowcase, 'H_3(2^2, 0^6)', 3, True,
     [EMPTY, TORUS, (1, 'complex', 0, (0, 0), 0), (1, 'complex', 2, (1, 1), 0)], 0),
    (gap_group, 'H_9(8^2)', 9, True,
     [TORUS, (2, 'real', 6, (3, 3), 0), (1, 'real', 4, (2, 2), 0)], 0),
]


@pytest.mark.parametrize('build, stratum, genus, orientable, expected, zeros', COVERS)
def test_rows(build, stratum, genus, orientable, expected, zeros):
    cover = build()
    assert str(cover.stratum()) == stratum
    assert cover.genus() == genus
    assert cover.is_orientable() is orientable
    assert rows(cover.isotypic_hodge_data()) == expected
    assert cover.lyapunov_exponents_forced_zeros() == zeros


@pytest.mark.parametrize('swap', [True, False])
def test_order_of_complex_pair(swap):
    # the covers by [h, v] and [v, h] have inverse local monodromies: the
    # member of the pair with p >= q is not the same
    UCF = UniversalCyclotomicField()
    H = MatrixGroup([matrix(GF(3), [[1, 1, 0], [0, 1, 0], [0, 0, 1]]),
                     matrix(GF(3), [[1, 0, 0], [0, 1, 1], [0, 0, 1]])])
    h, v = H.gens()
    cover = torus().regular_cover(H, [v, h] if swap else [h, v])
    assert str(cover.stratum()) == 'H_10(2^9)'
    assert cover.genus() == 10
    data = cover.isotypic_hodge_data()
    assert rows(data) == [TORUS] + [(1, 'complex', 0, (0, 0), 0)] * 4 + [(3, 'complex', 3, (2, 1), 3)]
    value = UCF(data[-1]['character'](h * v * ~h * ~v))
    assert value == (3 * UCF.zeta(3) if swap else -3 * UCF.zeta(3) - 3)


def test_keys():
    cover = cyclic_pillowcase()
    data = cover.isotypic_hodge_data()
    for row in data:
        assert set(row) == {'character', 'real_character', 'dimension', 'type',
                            'multiplicity', 'signature', 'zeros'}
    assert [row['real_character'] for row in data] == list(cover._real_characters()[0])


def test_lyapunov_exponents():
    cover = complex_pair()
    chi = cover.isotypic_hodge_data()[1]['real_character']
    options = {'teichmueller_time': 1000, 'nb_experiments': 10, 'seed': 1}

    # multiplicity times dimension
    exponents, = cover.lyapunov_exponents_H_plus(isotypic_decomposition=chi, **options)
    assert len(exponents) == 4

    # the last two exponents are the forced zeros; 4 standard errors
    _, tests = cover.lyapunov_exponents_H_plus(isotypic_decomposition={chi: 2},
                                               zero_test=True, **options)
    t = tests[0]
    assert t.alpha - t.reference < 4 * t.error
