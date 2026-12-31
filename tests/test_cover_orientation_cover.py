#*****************************************************************************
#       Copyright (C) 2026 Vincent Delecroix <20100.delecroix@gmail.com>
#
#  Distributed under the terms of the GNU General Public License (GPL)
#  as published by the Free Software Foundation; either version 2 of
#  the License, or (at your option) any later version.
#                  https://www.gnu.org/licenses/
#*****************************************************************************
r"""
Orientation cover of regular covers and Hodge data of its anti-invariant part.
"""

import pytest

from sage.all import GF, MatrixGroup, QuaternionGroup, SymmetricGroup, Zmod, matrix

from surface_dynamics import Stratum, iet

TAUTOLOGICAL = (1, 'real', 2, (1, 1), 0)


def rows(data):
    return [(int(row['dimension']), row['type'], int(row['multiplicity']),
             tuple(int(x) for x in row['signature']), int(row['zeros']))
            for row in data]


def nonzero(data):
    return sorted(row for row in rows(data) if row[2])


def plus_and_minus(cover, tau):
    plus = []
    minus = []
    for row in cover.isotypic_hodge_data():
        (plus if row['character'](tau) == row['dimension'] else minus).append(row)
    return plus, minus


def pillow():
    return iet.GeneralizedPermutation('c a a', 'b b c', alphabet='abc')


def cyclic3():
    return pillow().regular_cover(Zmod(3), [1, 1, 0])


def cyclic5():
    return pillow().regular_cover(Zmod(5), [2, 1, 3])


def symmetric():
    S = SymmetricGroup(3)
    s, t = S.gens()
    return pillow().regular_cover(S, [s, t, s * t])


def quaternion():
    G = QuaternionGroup()
    a, b = G.gens()
    return pillow().regular_cover(G, [a, b, a])


def heisenberg():
    H = MatrixGroup([matrix(GF(3), [[1, 1, 0], [0, 1, 0], [0, 0, 1]]),
                     matrix(GF(3), [[1, 0, 0], [0, 1, 1], [0, 0, 1]])])
    x, y = H.gens()
    return pillow().regular_cover(H, [x, y, x * y])


def genus_four():
    p = iet.GeneralizedPermutation('e a a', 'b b c c d d e')
    return p.regular_cover(Zmod(3), [1, 2, 2, 2, 2])


def reduced_base():
    p = Stratum({2: 1, -1: 2}, k=2).permutation_representative()
    return p.regular_cover(Zmod(2), [1, 1, 1, 1])


def orientable_over_torus():
    return iet.Permutation('a b', 'b a').regular_cover(Zmod(2), [1, 1])


def orientable_over_quadratic():
    p = iet.GeneralizedPermutation('a a b', 'b c c')
    return p.regular_cover(Zmod(4), [1, 2, 1])


COVERS = [
    (cyclic3, 'Q_2(1^4)', 'H_5(2^4)',
     [(1, 'complex', 2, (1, 1), 0), TAUTOLOGICAL]),
    (cyclic5, 'Q_4(3^4)', 'H_9(4^4)',
     [(1, 'complex', 2, (2, 0), 2)] * 2 + [TAUTOLOGICAL]),
    (symmetric, 'Q_2(1^4)', 'H_5(2^4)',
     [TAUTOLOGICAL, (2, 'real', 2, (1, 1), 0)]),
    (quaternion, 'Q_2(2^6, -1^8)', 'H_7(1^12)',
     [TAUTOLOGICAL, (2, 'quaternionic', 4, (2, 2), 0)]),
    (heisenberg, 'Q_10(1^36)', 'H_37(2^36)',
     [(1, 'complex', 2, (1, 1), 0)] * 2 + [(1, 'complex', 2, (2, 0), 2)] * 2
     + [TAUTOLOGICAL, (3, 'complex', 6, (3, 3), 0)]),
    (genus_four, 'Q_4(7, 1^5)', 'H_10(8, 2^5)',
     [(1, 'complex', 4, (4, 0), 4), (1, 'real', 4, (2, 2), 0)]),
    (reduced_base, 'Q_2(2^2)', 'H_3(1^4)', [TAUTOLOGICAL]),
]


@pytest.mark.parametrize('build, stratum, cover_stratum, expected', COVERS)
def test_not_orientable(build, stratum, cover_stratum, expected):
    c = build()
    assert not c.is_orientable()
    assert str(c.stratum(fake_zeros=False)) == stratum

    cc, tau = c.orientation_cover(certificate=True)
    assert cc.is_orientable()
    assert str(cc.stratum(fake_zeros=False)) == cover_stratum
    assert cc.stratum(fake_zeros=False) == c.stratum(fake_zeros=False).orientation_cover()
    assert cc.degree() == 2 * c.degree()
    assert tau.order() == 2

    plus, minus = plus_and_minus(cc, tau)
    assert nonzero(minus) == sorted(expected)
    assert nonzero(plus) == nonzero(c.isotypic_hodge_data())


@pytest.mark.parametrize('build', [orientable_over_torus, orientable_over_quadratic])
def test_orientable(build):
    c = build()
    assert c.orientation_cover() is c
    cover, tau = c.orientation_cover(certificate=True)
    assert cover is c
    assert tau is None


def test_trivial_group():
    options = dict(nb_experiments=2, teichmueller_time=100, seed=1)
    q = iet.GeneralizedPermutation('a a b c d', 'b e d c f f e')
    c = q.regular_cover(Zmod(1), [0] * 6)
    cc, tau = c.orientation_cover(certificate=True)
    row, = plus_and_minus(cc, tau)[1]
    assert row['multiplicity'] == 4
    exponents = cc.lyapunov_exponents_H_plus(isotypic_decomposition=row['real_character'], **options)
    assert exponents == [q.lyapunov_exponents_H_minus(**options)]


def test_exponents_H_minus():
    cc, tau = cyclic5().orientation_cover(certificate=True)
    minus = plus_and_minus(cc, tau)[1]
    exponents = cc.lyapunov_exponents_H_plus(
        isotypic_decomposition=[row['real_character'] for row in minus],
        nb_experiments=4, teichmueller_time=200, seed=1)
    assert [len(x) for x in exponents] == [1, 2, 2]
