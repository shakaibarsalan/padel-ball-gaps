# padel-ball-gaps

A padel ball disappears all the time: behind the net, behind a player, against the glass. This fills in where it was, and says how far off each filled position may be.

![A real rally from the 2022 Barcelona final. After every 14 pictures, 6 are hidden and filled in again.](docs/rally.gif)

The rally is real, only the court is drawn. After every 14 pictures I take 6 away and fill them again, once with a straight line and once with this code.

## Results

I took the ball positions of two finals from [PadelTracker100](https://zenodo.org/records/17020011), hid pieces of them and compared the fills with the real ball. The settings of the fill come from the women's final. The table is the men's final, which I only used for the test.

![Share of filled positions within one ball width of the real ball](docs/within-a-ball.svg)

| Hidden pictures in a row | Straight line | Smooth curve | Two flights |
|---|---|---|---|
| 1 | 5.1 px, 86% | 3.6 px, 91% | **2.9 px, 93%** |
| 3 | 9.2 px, 71% | 5.6 px, 84% | **4.4 px, 88%** |
| 5 | 13.8 px, 58% | 8.1 px, 75% | **6.2 px, 83%** |
| 8 | 23.4 px, 28% | 13.1 px, 62% | **10.7 px, 70%** |
| 12 | 38.7 px, 14% | 20.9 px, 48% | **18.5 px, 54%** |

Each cell has the average distance to the real ball and the share of positions within one ball width (10 px in a 1920 px wide picture). 25 pictures are one second. There are about 2,500 to 2,900 hidden pieces per row. The straight line goes from the last to the next seen position frame by frame, as most trackers do it. The curve and the flights use the corrected clock below; with it, the line gets 66% at five pictures.

## How it works

**1. Fix the clock.** Every sixth frame in these videos repeats the frame before it: a 25 fps broadcast saved as 30 fps. The ball seems to stop for one frame, so any speed taken from frame numbers is wrong. The code finds the repeats from the ball positions alone (in 323 of 339 rallies) and gives every picture its true time. Gravity then comes out at 1.5 px per picture², which fits a court that is 76 px per metre at the far glass and 148 px at the near one.

**2. One flight or two.** In the air a ball follows one curve: a straight line plus gravity. If the same curve fits both sides of the gap, that is the fill. If not, the ball touched something in between. Then the code follows the flight before the gap forwards and the flight after it backwards, and joins them where they meet. That point is the bounce, the glass or the racket.

**3. Say how sure it is.** Every fill has a stated error that four out of five fills should stay below. It grows with the length of the gap. It also grows when the two flights pass each other without meeting, because then the ball probably touched two things. On the men's final 80.6% of 81,773 filled positions were inside it. For automatic scoring that matters more than the average: keep only the fills with a stated error up to 10 px (41% of them) and 90% are within a ball width.

## Live or a moment later

Following the ball live, with only the past known, is much harder. Over 5 hidden pictures the flight model is within a ball width 54% of the time. If the scorer waits until the ball has been back for 8 pictures, a third of a second, it is 83%.

## Use it

```bash
pip install git+https://github.com/shakaibarsalan/padel-ball-gaps
python -m padel_ball_gaps ball.csv filled.csv --max-error 20
```

`ball.csv` has one row per frame with `frame,x,y`. Leave `x` and `y` empty where the detector saw nothing. The output has every frame that was seen or filled:

```
frame,x,y,from,error
11,554.0,370.8,seen,
12,568.0,368.0,flight,2.3
```

`from` is `seen`, `flight` or `contact`. It needs only numpy and fills a 25 minute match in half a second on a laptop.

## Run the test yourself

```bash
pip install -e ".[draw]"
python experiments/get_data.py        # 70 MB from Zenodo, labels only, no video
python experiments/hide_and_fill.py   # about a minute
python experiments/draw.py            # the pictures above
```

## Limits

- It fills gaps, it doesn't find the ball. The positions have to come from a detector.
- Gaps longer than 12 pictures (half a second) stay empty. In the two matches the ball is missing 1,391 times, and 1,101 of these gaps are filled.
- The test hides pictures where the ball was visible. Real gaps may be harder, because the ball often vanishes exactly when it hits something.
- One camera, one tournament. For another camera, gravity in pixels has to be measured again (`GRAVITY` in `fill.py`). With two synced cameras I'd fit the flights in metres, and most of the guessing goes away.

## Data

Ball positions: PadelTracker100 ([Zenodo](https://zenodo.org/records/17020011), [paper](https://doi.org/10.1016/j.dib.2026.112546)), CC BY 4.0. They are not in this repo, `get_data.py` fetches them.
