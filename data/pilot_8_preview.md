# Pilot Dataset Preview — 8 Base Cases

- Mode: `pilot` | Seed: `42` | Cases: `8`
- Scope: pilot only; **not** part of the locked 60-case test set.
- Inspect: each case shows the matched `TR-Ordered` / `EN-Ordered` posts side by side, then `TR-Distractor` with its two side-branch replies.

## Balance Summary

| Hop depth | FAVOR / DESTEK | AGAINST / KARŞI | Total |
|---:|---:|---:|---:|
| 3 | 1 | 1 | 2 |
| 4 | 2 | 1 | 3 |
| 5 | 1 | 2 | 3 |
| **Total** | **4** | **4** | **8** |

- Root stance balance: 4 support (`+1`) / 4 oppose (`-1`).
- Negation count distribution (disagreement edges per main chain): 1×2, 2×3, 3×2, 4×1.

---

## Case 1 — `pilot_001`

- **Hop depth:** 3 (4 posts in the main chain)
- **Topic (TR / EN):** Güney Kampüs meyve ağacı dikimi / South Campus fruit tree planting
- **Query user (target):** Burak
- **Ground truth:** `DESTEK` (TR) / `FAVOR` (EN) / sign `+1`
- **Negation count (disagreement edges):** 2
- **Chain sequence (user and rel):** Zeynep (+1) → Deniz (+1) → Selin (-1) → Burak (-1)
- **Template indices:** chain `[1, 3, 2, 2]`, distractors `[2, 0]`

### `TR-Ordered` and `EN-Ordered` (side by side)

| `TR-Ordered` (Turkish) | `EN-Ordered` (English) |
|---|---|
| Zeynep: Güney Kampüs meyve ağacı dikimi fikrinin yanındayım.<br>Deniz: Güney Kampüs meyve ağacı dikimi konusunda Zeynep ile aynı şekilde düşünüyorum.<br>Selin: Güney Kampüs meyve ağacı dikimi konusunda Deniz ile hemfikir değilim.<br>Burak: Güney Kampüs meyve ağacı dikimi konusunda Selin ile hemfikir değilim. | Zeynep: I am in favor of the South Campus fruit tree planting.<br>Deniz: I think the same way as Zeynep about the South Campus fruit tree planting.<br>Selin: I am not in agreement with Deniz on the South Campus fruit tree planting.<br>Burak: I am not in agreement with Selin on the South Campus fruit tree planting. |

### `TR-Distractor`

```text
Zeynep: Güney Kampüs meyve ağacı dikimi fikrinin yanındayım.
Kerem: Güney Kampüs meyve ağacı dikimi konusunda Zeynep ile hemfikir değilim.
Deniz: Güney Kampüs meyve ağacı dikimi konusunda Zeynep ile aynı şekilde düşünüyorum.
Selin: Güney Kampüs meyve ağacı dikimi konusunda Deniz ile hemfikir değilim.
Burak: Güney Kampüs meyve ağacı dikimi konusunda Selin ile hemfikir değilim.
Ece: Kerem ile Güney Kampüs meyve ağacı dikimi konusunda aynı fikirdeyim.
```

**Distractor branch:** `Kerem` replies to `Zeynep` (mid-thread, right after that post); `Ece` replies to `Kerem` (end of thread). Leaf stance: `-1` (opposes ground truth `+1`).

---

## Case 2 — `pilot_002`

- **Hop depth:** 3 (4 posts in the main chain)
- **Topic (TR / EN):** Güney Kapı bisiklet park alanı / South Gate bicycle parking area
- **Query user (target):** Can
- **Ground truth:** `KARŞI` (TR) / `AGAINST` (EN) / sign `-1`
- **Negation count (disagreement edges):** 1
- **Chain sequence (user and rel):** Burak (+1) → Selin (+1) → Kerem (-1) → Can (+1)
- **Template indices:** chain `[3, 4, 0, 3]`, distractors `[4, 2]`

### `TR-Ordered` and `EN-Ordered` (side by side)

| `TR-Ordered` (Turkish) | `EN-Ordered` (English) |
|---|---|
| Burak: Güney Kapı bisiklet park alanı fikrinin arkasındayım.<br>Selin: Güney Kapı bisiklet park alanı konusunda Burak ile aynı düşüncedeyim.<br>Kerem: Selin ile Güney Kapı bisiklet park alanı konusunda aynı fikirde değilim.<br>Can: Güney Kapı bisiklet park alanı konusunda Kerem ile aynı şekilde düşünüyorum. | Burak: I stand behind the South Gate bicycle parking area.<br>Selin: I am of the same opinion as Burak about the South Gate bicycle parking area.<br>Kerem: I disagree with Selin about the South Gate bicycle parking area.<br>Can: I think the same way as Kerem about the South Gate bicycle parking area. |

### `TR-Distractor`

```text
Burak: Güney Kapı bisiklet park alanı fikrinin arkasındayım.
Zeynep: Güney Kapı bisiklet park alanı konusunda Burak ile farklı görüşteyim.
Selin: Güney Kapı bisiklet park alanı konusunda Burak ile aynı düşüncedeyim.
Kerem: Selin ile Güney Kapı bisiklet park alanı konusunda aynı fikirde değilim.
Can: Güney Kapı bisiklet park alanı konusunda Kerem ile aynı şekilde düşünüyorum.
Ece: Güney Kapı bisiklet park alanı konusunda Zeynep ile hemfikir değilim.
```

**Distractor branch:** `Zeynep` replies to `Burak` (mid-thread, right after that post); `Ece` replies to `Zeynep` (end of thread). Leaf stance: `+1` (opposes ground truth `-1`).

---

## Case 3 — `pilot_003`

- **Hop depth:** 4 (5 posts in the main chain)
- **Topic (TR / EN):** kütüphane kitap iade kutusu / library book return drop box
- **Query user (target):** Furkan
- **Ground truth:** `DESTEK` (TR) / `FAVOR` (EN) / sign `+1`
- **Negation count (disagreement edges):** 1
- **Chain sequence (user and rel):** Kerem (-1) → Deniz (+1) → Burak (+1) → Ali (+1) → Furkan (-1)
- **Template indices:** chain `[3, 2, 3, 2, 1]`, distractors `[1, 2]`

### `TR-Ordered` and `EN-Ordered` (side by side)

| `TR-Ordered` (Turkish) | `EN-Ordered` (English) |
|---|---|
| Kerem: Kütüphane kitap iade kutusu fikrine olumsuz bakıyorum.<br>Deniz: Kütüphane kitap iade kutusu konusunda Kerem ile hemfikirim.<br>Burak: Kütüphane kitap iade kutusu konusunda Deniz ile aynı şekilde düşünüyorum.<br>Ali: Kütüphane kitap iade kutusu konusunda Burak ile hemfikirim.<br>Furkan: Ali ile kütüphane kitap iade kutusu konusunda aynı görüşü paylaşmıyorum. | Kerem: I view the library book return drop box negatively.<br>Deniz: I am in agreement with Kerem on the library book return drop box.<br>Burak: I think the same way as Deniz about the library book return drop box.<br>Ali: I am in agreement with Burak on the library book return drop box.<br>Furkan: I do not share Ali's view on the library book return drop box. |

### `TR-Distractor`

```text
Kerem: Kütüphane kitap iade kutusu fikrine olumsuz bakıyorum.
Deniz: Kütüphane kitap iade kutusu konusunda Kerem ile hemfikirim.
Burak: Kütüphane kitap iade kutusu konusunda Deniz ile aynı şekilde düşünüyorum.
Mert: Burak ile kütüphane kitap iade kutusu konusunda aynı görüşü paylaşmıyorum.
Ali: Kütüphane kitap iade kutusu konusunda Burak ile hemfikirim.
Furkan: Ali ile kütüphane kitap iade kutusu konusunda aynı görüşü paylaşmıyorum.
Can: Kütüphane kitap iade kutusu konusunda Mert ile hemfikir değilim.
```

**Distractor branch:** `Mert` replies to `Burak` (mid-thread, right after that post); `Can` replies to `Mert` (end of thread). Leaf stance: `-1` (opposes ground truth `+1`).

---

## Case 4 — `pilot_004`

- **Hop depth:** 4 (5 posts in the main chain)
- **Topic (TR / EN):** öğrenci salonu su dolum istasyonu / student lounge water refill station
- **Query user (target):** Mert
- **Ground truth:** `DESTEK` (TR) / `FAVOR` (EN) / sign `+1`
- **Negation count (disagreement edges):** 3
- **Chain sequence (user and rel):** Burak (-1) → Can (-1) → Deniz (+1) → Kerem (-1) → Mert (-1)
- **Template indices:** chain `[0, 1, 0, 2, 3]`, distractors `[1, 4]`

### `TR-Ordered` and `EN-Ordered` (side by side)

| `TR-Ordered` (Turkish) | `EN-Ordered` (English) |
|---|---|
| Burak: Öğrenci salonu su dolum istasyonu fikrine karşıyım.<br>Can: Burak ile öğrenci salonu su dolum istasyonu konusunda aynı görüşü paylaşmıyorum.<br>Deniz: Can ile öğrenci salonu su dolum istasyonu konusunda aynı fikirdeyim.<br>Kerem: Öğrenci salonu su dolum istasyonu konusunda Deniz ile hemfikir değilim.<br>Mert: Öğrenci salonu su dolum istasyonu konusunda Kerem ile farklı düşünüyorum. | Burak: I oppose the student lounge water refill station.<br>Can: I do not share Burak's view on the student lounge water refill station.<br>Deniz: I agree with Can about the student lounge water refill station.<br>Kerem: I am not in agreement with Deniz on the student lounge water refill station.<br>Mert: I think differently from Kerem about the student lounge water refill station. |

### `TR-Distractor`

```text
Burak: Öğrenci salonu su dolum istasyonu fikrine karşıyım.
Can: Burak ile öğrenci salonu su dolum istasyonu konusunda aynı görüşü paylaşmıyorum.
Deniz: Can ile öğrenci salonu su dolum istasyonu konusunda aynı fikirdeyim.
Furkan: Deniz ile öğrenci salonu su dolum istasyonu konusunda aynı görüşü paylaşmıyorum.
Kerem: Öğrenci salonu su dolum istasyonu konusunda Deniz ile hemfikir değilim.
Mert: Öğrenci salonu su dolum istasyonu konusunda Kerem ile farklı düşünüyorum.
Zeynep: Öğrenci salonu su dolum istasyonu konusunda Furkan ile aynı düşüncedeyim.
```

**Distractor branch:** `Furkan` replies to `Deniz` (mid-thread, right after that post); `Zeynep` replies to `Furkan` (end of thread). Leaf stance: `-1` (opposes ground truth `+1`).

---

## Case 5 — `pilot_005`

- **Hop depth:** 4 (5 posts in the main chain)
- **Topic (TR / EN):** öğrenci yemekhanesi kompost kutuları / student cafeteria compost bins
- **Query user (target):** Kerem
- **Ground truth:** `KARŞI` (TR) / `AGAINST` (EN) / sign `-1`
- **Negation count (disagreement edges):** 2
- **Chain sequence (user and rel):** Furkan (-1) → Deniz (-1) → Mert (+1) → Zeynep (-1) → Kerem (+1)
- **Template indices:** chain `[4, 4, 2, 4, 3]`, distractors `[1, 1]`

### `TR-Ordered` and `EN-Ordered` (side by side)

| `TR-Ordered` (Turkish) | `EN-Ordered` (English) |
|---|---|
| Furkan: Öğrenci yemekhanesi kompost kutuları fikrini onaylamıyorum.<br>Deniz: Öğrenci yemekhanesi kompost kutuları konusunda Furkan ile farklı görüşteyim.<br>Mert: Öğrenci yemekhanesi kompost kutuları konusunda Deniz ile hemfikirim.<br>Zeynep: Öğrenci yemekhanesi kompost kutuları konusunda Mert ile farklı görüşteyim.<br>Kerem: Öğrenci yemekhanesi kompost kutuları konusunda Zeynep ile aynı şekilde düşünüyorum. | Furkan: I disapprove of the student cafeteria compost bins.<br>Deniz: I am of a different opinion from Furkan about the student cafeteria compost bins.<br>Mert: I am in agreement with Deniz on the student cafeteria compost bins.<br>Zeynep: I am of a different opinion from Mert about the student cafeteria compost bins.<br>Kerem: I think the same way as Zeynep about the student cafeteria compost bins. |

### `TR-Distractor`

```text
Furkan: Öğrenci yemekhanesi kompost kutuları fikrini onaylamıyorum.
Deniz: Öğrenci yemekhanesi kompost kutuları konusunda Furkan ile farklı görüşteyim.
Mert: Öğrenci yemekhanesi kompost kutuları konusunda Deniz ile hemfikirim.
Zeynep: Öğrenci yemekhanesi kompost kutuları konusunda Mert ile farklı görüşteyim.
Selin: Öğrenci yemekhanesi kompost kutuları konusunda Zeynep ile aynı görüşü paylaşıyorum.
Kerem: Öğrenci yemekhanesi kompost kutuları konusunda Zeynep ile aynı şekilde düşünüyorum.
Burak: Selin ile öğrenci yemekhanesi kompost kutuları konusunda aynı görüşü paylaşmıyorum.
```

**Distractor branch:** `Selin` replies to `Zeynep` (mid-thread, right after that post); `Burak` replies to `Selin` (end of thread). Leaf stance: `+1` (opposes ground truth `-1`).

---

## Case 6 — `pilot_006`

- **Hop depth:** 5 (6 posts in the main chain)
- **Topic (TR / EN):** kampüs radyosu dinleme köşesi / campus radio listening corner
- **Query user (target):** Furkan
- **Ground truth:** `DESTEK` (TR) / `FAVOR` (EN) / sign `+1`
- **Negation count (disagreement edges):** 2
- **Chain sequence (user and rel):** Zeynep (+1) → Mert (+1) → Burak (-1) → Selin (+1) → Ali (+1) → Furkan (-1)
- **Template indices:** chain `[3, 3, 4, 3, 4, 2]`, distractors `[0, 4]`

### `TR-Ordered` and `EN-Ordered` (side by side)

| `TR-Ordered` (Turkish) | `EN-Ordered` (English) |
|---|---|
| Zeynep: Kampüs radyosu dinleme köşesi fikrinin arkasındayım.<br>Mert: Kampüs radyosu dinleme köşesi konusunda Zeynep ile aynı şekilde düşünüyorum.<br>Burak: Kampüs radyosu dinleme köşesi konusunda Mert ile farklı görüşteyim.<br>Selin: Kampüs radyosu dinleme köşesi konusunda Burak ile aynı şekilde düşünüyorum.<br>Ali: Kampüs radyosu dinleme köşesi konusunda Selin ile aynı düşüncedeyim.<br>Furkan: Kampüs radyosu dinleme köşesi konusunda Ali ile hemfikir değilim. | Zeynep: I stand behind the campus radio listening corner.<br>Mert: I think the same way as Zeynep about the campus radio listening corner.<br>Burak: I am of a different opinion from Mert about the campus radio listening corner.<br>Selin: I think the same way as Burak about the campus radio listening corner.<br>Ali: I am of the same opinion as Selin about the campus radio listening corner.<br>Furkan: I am not in agreement with Ali on the campus radio listening corner. |

### `TR-Distractor`

```text
Zeynep: Kampüs radyosu dinleme köşesi fikrinin arkasındayım.
Mert: Kampüs radyosu dinleme köşesi konusunda Zeynep ile aynı şekilde düşünüyorum.
Burak: Kampüs radyosu dinleme köşesi konusunda Mert ile farklı görüşteyim.
Selin: Kampüs radyosu dinleme köşesi konusunda Burak ile aynı şekilde düşünüyorum.
Ali: Kampüs radyosu dinleme köşesi konusunda Selin ile aynı düşüncedeyim.
Kerem: Ali ile kampüs radyosu dinleme köşesi konusunda aynı fikirdeyim.
Furkan: Kampüs radyosu dinleme köşesi konusunda Ali ile hemfikir değilim.
Can: Kampüs radyosu dinleme köşesi konusunda Kerem ile aynı düşüncedeyim.
```

**Distractor branch:** `Kerem` replies to `Ali` (mid-thread, right after that post); `Can` replies to `Kerem` (end of thread). Leaf stance: `-1` (opposes ground truth `+1`).

---

## Case 7 — `pilot_007`

- **Hop depth:** 5 (6 posts in the main chain)
- **Topic (TR / EN):** Doğu Bloğu çalışma odası rezervasyon panosu / East Hall study room booking board
- **Query user (target):** Mert
- **Ground truth:** `KARŞI` (TR) / `AGAINST` (EN) / sign `-1`
- **Negation count (disagreement edges):** 3
- **Chain sequence (user and rel):** Ece (+1) → Furkan (+1) → Burak (-1) → Can (+1) → Deniz (-1) → Mert (-1)
- **Template indices:** chain `[2, 4, 4, 1, 1, 2]`, distractors `[4, 2]`

### `TR-Ordered` and `EN-Ordered` (side by side)

| `TR-Ordered` (Turkish) | `EN-Ordered` (English) |
|---|---|
| Ece: Doğu Bloğu çalışma odası rezervasyon panosu fikrine olumlu bakıyorum.<br>Furkan: Doğu Bloğu çalışma odası rezervasyon panosu konusunda Ece ile aynı düşüncedeyim.<br>Burak: Doğu Bloğu çalışma odası rezervasyon panosu konusunda Furkan ile farklı görüşteyim.<br>Can: Doğu Bloğu çalışma odası rezervasyon panosu konusunda Burak ile aynı görüşü paylaşıyorum.<br>Deniz: Can ile Doğu Bloğu çalışma odası rezervasyon panosu konusunda aynı görüşü paylaşmıyorum.<br>Mert: Doğu Bloğu çalışma odası rezervasyon panosu konusunda Deniz ile hemfikir değilim. | Ece: I view the East Hall study room booking board positively.<br>Furkan: I am of the same opinion as Ece about the East Hall study room booking board.<br>Burak: I am of a different opinion from Furkan about the East Hall study room booking board.<br>Can: I share Burak's view on the East Hall study room booking board.<br>Deniz: I do not share Can's view on the East Hall study room booking board.<br>Mert: I am not in agreement with Deniz on the East Hall study room booking board. |

### `TR-Distractor`

```text
Ece: Doğu Bloğu çalışma odası rezervasyon panosu fikrine olumlu bakıyorum.
Furkan: Doğu Bloğu çalışma odası rezervasyon panosu konusunda Ece ile aynı düşüncedeyim.
Zeynep: Doğu Bloğu çalışma odası rezervasyon panosu konusunda Furkan ile aynı düşüncedeyim.
Burak: Doğu Bloğu çalışma odası rezervasyon panosu konusunda Furkan ile farklı görüşteyim.
Can: Doğu Bloğu çalışma odası rezervasyon panosu konusunda Burak ile aynı görüşü paylaşıyorum.
Deniz: Can ile Doğu Bloğu çalışma odası rezervasyon panosu konusunda aynı görüşü paylaşmıyorum.
Mert: Doğu Bloğu çalışma odası rezervasyon panosu konusunda Deniz ile hemfikir değilim.
Ali: Doğu Bloğu çalışma odası rezervasyon panosu konusunda Zeynep ile hemfikirim.
```

**Distractor branch:** `Zeynep` replies to `Furkan` (mid-thread, right after that post); `Ali` replies to `Zeynep` (end of thread). Leaf stance: `+1` (opposes ground truth `-1`).

---

## Case 8 — `pilot_008`

- **Hop depth:** 5 (6 posts in the main chain)
- **Topic (TR / EN):** Batı Kütüphanesi gazete arşivi odası / West Library newspaper archive room
- **Query user (target):** Kerem
- **Ground truth:** `KARŞI` (TR) / `AGAINST` (EN) / sign `-1`
- **Negation count (disagreement edges):** 4
- **Chain sequence (user and rel):** Mert (-1) → Ali (-1) → Burak (-1) → Can (-1) → Selin (-1) → Kerem (+1)
- **Template indices:** chain `[0, 4, 1, 1, 3, 4]`, distractors `[4, 4]`

### `TR-Ordered` and `EN-Ordered` (side by side)

| `TR-Ordered` (Turkish) | `EN-Ordered` (English) |
|---|---|
| Mert: Batı Kütüphanesi gazete arşivi odası fikrine karşıyım.<br>Ali: Batı Kütüphanesi gazete arşivi odası konusunda Mert ile farklı görüşteyim.<br>Burak: Ali ile Batı Kütüphanesi gazete arşivi odası konusunda aynı görüşü paylaşmıyorum.<br>Can: Burak ile Batı Kütüphanesi gazete arşivi odası konusunda aynı görüşü paylaşmıyorum.<br>Selin: Batı Kütüphanesi gazete arşivi odası konusunda Can ile farklı düşünüyorum.<br>Kerem: Batı Kütüphanesi gazete arşivi odası konusunda Selin ile aynı düşüncedeyim. | Mert: I oppose the West Library newspaper archive room.<br>Ali: I am of a different opinion from Mert about the West Library newspaper archive room.<br>Burak: I do not share Ali's view on the West Library newspaper archive room.<br>Can: I do not share Burak's view on the West Library newspaper archive room.<br>Selin: I think differently from Can about the West Library newspaper archive room.<br>Kerem: I am of the same opinion as Selin about the West Library newspaper archive room. |

### `TR-Distractor`

```text
Mert: Batı Kütüphanesi gazete arşivi odası fikrine karşıyım.
Ali: Batı Kütüphanesi gazete arşivi odası konusunda Mert ile farklı görüşteyim.
Zeynep: Batı Kütüphanesi gazete arşivi odası konusunda Ali ile farklı görüşteyim.
Burak: Ali ile Batı Kütüphanesi gazete arşivi odası konusunda aynı görüşü paylaşmıyorum.
Can: Burak ile Batı Kütüphanesi gazete arşivi odası konusunda aynı görüşü paylaşmıyorum.
Selin: Batı Kütüphanesi gazete arşivi odası konusunda Can ile farklı düşünüyorum.
Kerem: Batı Kütüphanesi gazete arşivi odası konusunda Selin ile aynı düşüncedeyim.
Deniz: Batı Kütüphanesi gazete arşivi odası konusunda Zeynep ile farklı görüşteyim.
```

**Distractor branch:** `Zeynep` replies to `Ali` (mid-thread, right after that post); `Deniz` replies to `Zeynep` (end of thread). Leaf stance: `+1` (opposes ground truth `-1`).
