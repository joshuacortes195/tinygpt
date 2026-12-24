// what the 27M model really thought at each step of writing this title, straight from the published weights
// starting from the end-of-text marker and a new line. every list is its top 16 guesses with their chances
// "M" and " Ch" are word pieces, the model builds rarer words out of those
type Guess = [text: string, chance: number]

export const TITLE = 'Chocolate Chip Cookies'

export const STEPS: { pick: string; guesses: Guess[] }[] = [
  {
    pick: 'Chocolate',
    guesses: [
      ['M', 0.0371], ['P', 0.0344], ['S', 0.0326], ['B', 0.032], ['C', 0.0298], ['Chicken', 0.0258], ['H', 0.0228], ['G', 0.0224],
      ['Chocolate', 0.0193], ['L', 0.018], ['F', 0.0175], ['R', 0.0165], ['T', 0.016], ['Easy', 0.0155], ['D', 0.015], ['A', 0.0146],
    ],
  },
  {
    pick: 'Chip',
    guesses: [
      ['Chip', 0.2071], ['-', 0.0615], ['Peanut', 0.0507], ['M', 0.0413], ['Pie', 0.0333], ['E', 0.0279], ['Ch', 0.0263], ['Cherry', 0.0198],
      ['Fudge', 0.0185], ['Cake', 0.018], ['Min', 0.0154], ['Pudding', 0.0148], ['T', 0.0134], ['S', 0.0119], ['Zucchini', 0.0114], ['B', 0.0106],
    ],
  },
  {
    pick: 'Cookies',
    guesses: [
      ['Cookies', 0.267], ['Cookie', 0.0709], ['Cheesecake', 0.0658], ['Cake', 0.0477], ['Pie', 0.0455], ['Oatmeal', 0.0248], ['Peanut', 0.0248], ['Banana', 0.0222],
      ['M', 0.0193], ['Pumpkin', 0.0171], ['Pound', 0.0152], ['Muffins', 0.0139], ['-', 0.0136], ['Pudding', 0.0136], ['Bars', 0.0129], ['Pecan', 0.0116],
    ],
  },
]
