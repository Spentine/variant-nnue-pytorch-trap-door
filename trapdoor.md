After 12 moves (24 half-moves), the 28 outer squares of the board are removed along with the pieces on them, effectively making the rest of the game a 6x6 board.

Here's an example PGN (I added a comment explaining the mechanic's location but it's not in the actual PGN):

```
[Result "1-0"]
[FEN "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 - - prm/p8$qrbn snk/12"]
[GameOver "1"]
[TimeControl "180+0"]
[Variant "Trap Door"]
[CurrentMove "33"]

1. e4 e5
2. Nf3 Nc6
3. Bc4 Bc5
4. c3 Nf6
5. d3 d6
6. h3 Be6
7. Be3 Bxe3
8. fxe3 Bxc4
9. dxc4 Qd7
10. Qe2 Ke7
11. Nbd2 h6
12. Kf2 b6
(BOARD SHRINKS TO 6x6)
13. g3 Ng4+
14. Kg2 Ke6
15. Nb3 Ne7
16. Qd3 Nf6
17. Ng5# 1-0
```

The `variant.ini` file will have the property:
```
[trapdoor:chess]
shrinkPly = 24
```

Which indicates that after 24 plies, the board will shrink to a 6x6.