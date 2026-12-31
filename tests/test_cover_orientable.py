#*****************************************************************************
#       Copyright (C) 2026 Vincent Delecroix <20100.delecroix@gmail.com>
#
#  Distributed under the terms of the GNU General Public License (GPL)
#  as published by the Free Software Foundation; either version 2 of
#  the License, or (at your option) any later version.
#                  https://www.gnu.org/licenses/
#*****************************************************************************
r"""
Whether a permutation cover is a translation surface.
"""

from itertools import product

import pytest

from sage.all import Zmod
from sage.libs.gap.libgap import libgap

from surface_dynamics import Stratum, iet


def two_labels_one_element():
    r"""
    Return a regular cover of the pillowcase with four simple poles in which
    two labels carry the same group element with different signs.
    """
    p = iet.GeneralizedPermutation('c a a', 'b b c', alphabet='abc')
    G = libgap.AbelianGroup([2, 2])
    f1, f2 = G.GeneratorsOfGroup()
    return p.regular_cover(G, [f1, f1 * f2, f1 * f2])


def reduced_base():
    r"""
    Return a regular cover of a reduced generalized permutation.
    """
    q = Stratum({2: 1, -1: 2}, k=2).permutation_representative()
    return q.regular_cover(Zmod(2), [1, 1, 1, 1])


def letter_on_both_lines():
    r"""
    Return a cover in which a letter on both lines joins two sheets of
    opposite signs.
    """
    p = iet.GeneralizedPermutation('0 1 2 2', '1 3 3 0')
    return p.cover(['(1,2)'] * 4)


COVERS = [
    (two_labels_one_element, 'Q_0(-1^4)'),
    (reduced_base, 'Q_2(2^2)'),
    (letter_on_both_lines, 'Q_2(2^2)'),
]


@pytest.mark.parametrize('build', [build for build, _ in COVERS])
def test_not_orientable(build):
    assert build().is_orientable() is False


@pytest.mark.parametrize('build, stratum', COVERS)
def test_stratum(build, stratum):
    assert str(build().stratum(fake_zeros=False)) == stratum


def test_abelian_base():
    p = iet.Permutation('a b c', 'c b a')
    assert p.regular_cover(Zmod(3), [1, 0, 2]).is_orientable() is True


@pytest.mark.parametrize('group, generating, orientable', [
    ('AbelianGroup([2, 2])', 42, 18),
    ('AbelianGroup([4])', 56, 8),
    ('SymmetricGroup(3)', 168, 24),
    ('DihedralGroup(8)', 336, 144),
])
def test_count(group, generating, orientable):
    p = iet.GeneralizedPermutation('c a a', 'b b c', alphabet='abc')
    G = libgap.eval(group)
    triples = [list(x) for x in product(G.AsList(), repeat=3)
               if libgap.Size(libgap.Subgroup(G, list(x))) == libgap.Size(G)]
    assert len(triples) == generating
    assert sum(p.regular_cover(G, x).is_orientable() for x in triples) == orientable
