# Flagged failure cases (blend baseline wrong; uniform or oracle right)

Check whether the stated cause is right; pick one for the figure.


## 639-2 — Object Reasoning — video PHe0bXAIuk0

**Q:** How does the phenomenon mainly introduced in the video happen?

- A. Fluctuations in income levels directly determine the availability of credit, which in turn impacts spending patterns and overall economic activity.
- B. Credit availability remains constant, while changes in spending habits and income levels create short-term fluctuations within a stable economic environment.
- C. Government policies and central bank interventions are the primary drivers of economic cycles, with spending, income, and credit playing a secondary role.
- D. Increased spending leads to higher incomes, encouraging further borrowing. Conversely, decreased spending reduces incomes resulting in a contraction.  ← answer

| method | pred | p(answer) | frames (s) |
|---|---|---|---|
| blind | A | 0.18 |  |
| uniform | D ✓ | 0.48 | 58, 174, 290, 406, 523, 639, 755, 871, 988, 1104, 1220, 1336, 1453, 1569, 1685, 1801 |
| relevance | D ✓ | 0.58 | 438, 494, 587, 707, 837, 838, 839, 840, 842, 843, 850, 855, 950, 953, 986, 1096 |
| var_raw | A | 0.27 | 189, 190, 193, 194, 195, 214, 469, 752, 753, 833, 834, 835, 836, 1465, 1466, 1518 |
| blend_a0.75 | A | 0.32 | 185, 494, 833, 834, 835, 836, 837, 838, 839, 840, 841, 842, 843, 986, 1472, 1539 |
| oracle | D ✓ | 0.79 | 116, 198, 269, 348, 469, 581, 710, 813, 855, 1026, 1046, 1278, 1465, 1466, 1511, 1743 |
| u8+top2_z | A | 0.22 | 116, 152, 348, 469, 581, 813, 837, 842, 994, 1046, 1278, 1511, 1606, 1743, 1774, 1828 |

## 649-1 — Information Synopsis — video mvpbZGwZ6_4

**Q:** What event is the video primarily discussing?

- A. A fundamental challenge to the Big Bang theory posed by JWST findings.  ← answer
- B. Unveiling of an Earth-like planet's detailed atmosphere by the James Webb Space Telescope (JWST).
- C. The announcement of the deepest view into space ever captured by the Hubble Space Telescope.
- D. A surprising confirmation of the Big Bang theory through JWST observations.

| method | pred | p(answer) | frames (s) |
|---|---|---|---|
| blind | B | 0.30 |  |
| uniform | A ✓ | 0.46 | 69, 207, 345, 484, 622, 761, 899, 1037, 1176, 1314, 1452, 1591, 1729, 1868, 2006, 2144 |
| relevance | B | 0.18 | 75, 135, 348, 349, 854, 856, 1407, 1409, 1410, 1630, 1631, 1634, 1635, 1705, 1706, 1707 |
| var_raw | B | 0.23 | 451, 456, 457, 458, 1541, 1542, 1543, 1654, 1696, 1697, 1698, 1699, 2044, 2187, 2188, 2189 |
| blend_a0.75 | B | 0.16 | 135, 348, 349, 854, 855, 856, 857, 1410, 1474, 1479, 1630, 1631, 1634, 1635, 1639, 1644 |
| oracle | A ✓ | 0.45 | 138, 415, 456, 457, 458, 691, 968, 1215, 1245, 1522, 1541, 1542, 1543, 1798, 2075, 2188 |
| u8+top2_z | A ✓ | 0.47 | 138, 339, 415, 456, 691, 968, 1121, 1245, 1522, 1541, 1654, 1696, 1798, 2041, 2075, 2188 |

## 692-1 — Action Recognition — video TF9I1GxNdJQ

**Q:** What happens to the computer in the video?

- A. It is controlled by others.
- B. Its software is broken.  ← answer
- C. Its hardware is broken.
- D. It generates virus.

| method | pred | p(answer) | frames (s) |
|---|---|---|---|
| blind | A | 0.25 |  |
| uniform | C | 0.39 | 57, 172, 287, 402, 518, 633, 748, 863, 978, 1093, 1208, 1323, 1439, 1554, 1669, 1784 |
| relevance | B ✓ | 0.48 | 664, 665, 666, 667, 672, 822, 824, 825, 871, 1109, 1214, 1282, 1340, 1341, 1732, 1733 |
| var_raw | C | 0.40 | 107, 108, 109, 110, 517, 531, 539, 637, 671, 672, 673, 909, 1206, 1488, 1489, 1728 |
| blend_a0.75 | D | 0.36 | 107, 517, 626, 667, 668, 669, 670, 671, 672, 673, 825, 909, 1294, 1296, 1490, 1761 |
| oracle | B ✓ | 0.73 | 107, 115, 275, 345, 575, 626, 646, 664, 666, 667, 805, 1036, 1266, 1496, 1598, 1726 |
| u8+top2_z | A | 0.28 | 6, 110, 115, 345, 575, 628, 672, 805, 848, 1013, 1036, 1115, 1266, 1286, 1496, 1726 |

## 800-3 — Attribute Perception — video Cb91B0wZYLE

**Q:** According to the video, which magic trick has a tutorial?

- A. Full circle.
- B. Jack Sandwich.
- C. Order from chaos.  ← answer
- D. Random or Ace.

| method | pred | p(answer) | frames (s) |
|---|---|---|---|
| blind | B | 0.26 |  |
| uniform | C ✓ | 0.62 | 63, 189, 315, 441, 567, 693, 819, 945, 1071, 1197, 1323, 1449, 1575, 1701, 1827, 1953 |
| relevance | D | 0.39 | 34, 38, 166, 168, 170, 530, 532, 533, 534, 536, 1014, 1096, 1338, 1339, 1416, 1483 |
| var_raw | B | 0.12 | 454, 458, 461, 462, 463, 464, 465, 466, 467, 468, 469, 470, 588, 589, 1094, 1098 |
| blend_a0.75 | D | 0.21 | 38, 166, 462, 463, 468, 469, 470, 536, 1094, 1095, 1096, 1097, 1098, 1100, 1768, 1858 |
| oracle | C ✓ | 0.67 | 126, 345, 378, 530, 536, 630, 675, 695, 782, 882, 1014, 1134, 1386, 1534, 1638, 1890 |
| u8+top2_z | C ✓ | 0.64 | 66, 126, 182, 193, 197, 378, 630, 675, 695, 882, 975, 985, 1134, 1386, 1638, 1890 |

## 699-1 — Action Recognition — video I2dv1jNM7gM

**Q:** In line with the video evidence, what does the team do in the first story?

- A. They are fighting with each other.
- B. They are watching a movie.
- C. They are filming.  ← answer
- D. They are saving a mermaid.

| method | pred | p(answer) | frames (s) |
|---|---|---|---|
| blind | C ✓ | 0.59 |  |
| uniform | C ✓ | 0.99 | 64, 194, 324, 454, 584, 714, 844, 974, 1104, 1234, 1364, 1494, 1624, 1754, 1884, 2014 |
| relevance | C ✓ | 0.92 | 64, 259, 481, 482, 493, 494, 495, 496, 497, 509, 510, 554, 759, 761, 847, 848 |
| var_raw | D | 0.17 | 1285, 1288, 1289, 1290, 1299, 1373, 1374, 1964, 1965, 1966, 1967, 1968, 1969, 2016, 2019, 2071 |
| blend_a0.75 | D | 0.10 | 381, 382, 383, 481, 482, 493, 494, 495, 496, 497, 509, 554, 759, 761, 847, 848 |
| oracle | C ✓ | 0.58 | 129, 146, 389, 481, 482, 493, 496, 649, 847, 848, 909, 1169, 1429, 1689, 1949, 1964 |
| u8+top2_z | C ✓ | 0.91 | 117, 129, 136, 170, 229, 278, 389, 649, 909, 1169, 1373, 1429, 1680, 1689, 1949, 1966 |

## 723-2 — Information Synopsis — video n5DXniZGkME

**Q:** Which conclusion cannot be drawn in the middle section, which features interviews with Australian women in the video?

- A. More government support policies for pregnant women and expectant fathers could increase fertility rates.
- B. Raising everyone's wage levels and reducing living costs could increase fertility rates.
- C. The increase in older mothers is one of the reasons for the decline in fertility rates.  ← answer
- D. There is an increase in older mothers in Australia.

| method | pred | p(answer) | frames (s) |
|---|---|---|---|
| blind | C ✓ | 0.44 |  |
| uniform | C ✓ | 0.54 | 84, 253, 421, 590, 759, 928, 1096, 1265, 1434, 1603, 1771, 1940, 2109, 2278, 2446, 2615 |
| relevance | A | 0.27 | 236, 237, 238, 239, 240, 293, 294, 624, 625, 626, 627, 628, 629, 1423, 1424, 1425 |
| var_raw | B | 0.15 | 1396, 1397, 1418, 1419, 1420, 1421, 1447, 1448, 1450, 1451, 1461, 1462, 1472, 1473, 1518, 1519 |
| blend_a0.75 | B | 0.14 | 1396, 1397, 1417, 1418, 1419, 1420, 1421, 1422, 1423, 1424, 1425, 1450, 1472, 1473, 1518, 1519 |
| oracle | C ✓ | 0.51 | 168, 249, 483, 506, 508, 843, 1181, 1447, 1448, 1450, 1518, 1646, 1745, 1856, 2193, 2531 |
| u8+top2_z | C ✓ | 0.43 | 168, 204, 208, 213, 217, 223, 229, 506, 843, 1181, 1354, 1435, 1518, 1856, 2193, 2531 |

## 856-3 — Temporal Reasoning — video 3HEYqZgC4ko

**Q:** Which of the following descriptions of the heroine's daily activities in a day is correct in chronological order?

- A. Shopping, doing laundry, making the bed.
- B. Online shopping, making the bed, doing laundry.
- C. Buy coffee, shop, make her bed.  ← answer
- D. None of the above.

| method | pred | p(answer) | frames (s) |
|---|---|---|---|
| blind | A | 0.21 |  |
| uniform | A | 0.18 | 58, 176, 293, 411, 528, 645, 763, 880, 998, 1115, 1233, 1350, 1467, 1585, 1702, 1820 |
| relevance | C ✓ | 0.72 | 13, 292, 336, 348, 389, 390, 404, 411, 449, 454, 455, 683, 710, 1318, 1872, 1873 |
| var_raw | D | 0.01 | 810, 811, 812, 818, 827, 834, 837, 841, 842, 843, 844, 851, 852, 853, 863, 879 |
| blend_a0.75 | A | 0.05 | 292, 348, 389, 390, 404, 449, 454, 710, 817, 825, 827, 841, 843, 846, 864, 1872 |
| oracle | C ✓ | 0.70 | 117, 142, 178, 251, 292, 352, 449, 476, 587, 822, 941, 1030, 1056, 1291, 1526, 1761 |
| u8+top2_z | A | 0.27 | 0, 117, 322, 352, 587, 738, 747, 751, 822, 969, 1056, 1291, 1323, 1377, 1526, 1761 |

## 649-3 — Action Reasoning — video mvpbZGwZ6_4

**Q:** Based on the video, what can be inferred about astronomers' reactions to the observations?

- A. They expected the findings and feel it confirms current models.
- B. They are surprised and questioning existing cosmological theories.  ← answer
- C. They are reassured about the viability of the ΛCDM model.
- D. They believe the JWST is producing inaccurate results.

| method | pred | p(answer) | frames (s) |
|---|---|---|---|
| blind | B ✓ | 0.96 |  |
| uniform | B ✓ | 0.98 | 69, 207, 345, 484, 622, 761, 899, 1037, 1176, 1314, 1452, 1591, 1729, 1868, 2006, 2144 |
| relevance | C | 0.04 | 1125, 1126, 1127, 1128, 1129, 1130, 1131, 1132, 1133, 1134, 1135, 1136, 1137, 1138, 1139, 1816 |
| var_raw | B ✓ | 0.93 | 472, 597, 1356, 1357, 1358, 1678, 1679, 1680, 1681, 1798, 1799, 1999, 2033, 2102, 2188, 2189 |
| blend_a0.75 | C | 0.04 | 597, 911, 916, 1126, 1127, 1129, 1131, 1132, 1133, 1134, 1135, 1136, 1137, 1138, 1139, 1681 |
| oracle | B ✓ | 0.97 | 123, 138, 415, 597, 664, 691, 897, 968, 1003, 1211, 1245, 1522, 1544, 1798, 2075, 2188 |
| u8+top2_z | B ✓ | 0.99 | 138, 395, 415, 601, 691, 933, 968, 1085, 1090, 1245, 1511, 1522, 1714, 1798, 2075, 2083 |
