import LostCities

open LostCities
namespace Checks

#guard score [] == 0
#guard score [0] == -40
#guard score [11,10] == -1
#guard score [11,10,9] == 7 && score [11,10,8] == 6
#guard score [11,10,9,8] == 14 && score [11,10,9,0] == 14
#guard (List.range 6).map Budget.required == [0,3,5,7,9,10]
#guard OpenChoice.threeCap 8 == 7 && OpenChoice.threeCap 7 == 6
#guard score [11,10,9,8,7,6,5,4] == 52
#guard score [11,10,9,8,7,6,5,4,3,2,1,0] == 156
#guard !playable [3] 0 && playable [0] 1 && playable [3] 4
#guard !playable [4] 3

def fixed : Chance := fun _ => (Equiv.refl _, false)
def start := deal (fixed 0).1 false (fun _ _ _ => none)
def discard : Plan := fun _ => ⟨0,false,none⟩
def openOnce : Plan := fun i => ⟨0,i.ply == 0,none⟩
def after := step start 0 0 ⟨0,false,none⟩

#guard start.stock.length == 44 && after.stock.length == 43
#guard after.hand false 0 == 16 && after.actor
#guard after.pile 0 == [0]
#guard !legal after ⟨0,false,some 0⟩
#guard legal after ⟨4,false,some 0⟩
#guard legal after ⟨0,true,some 0⟩
#guard (step after 0 1 ⟨4,false,some 0⟩).stock.length == 43
#guard (step after 0 1 ⟨4,false,some 0⟩).hand true 4 == 0
#guard margin discard discard fixed == 0
-- P0 plays a wager on ply zero. P1 leads rounds two and three.
#guard margin openOnce discard fixed == -40
-- Both use the opening plan. P1's first card is rank 7, so P1 loses 13
-- points in each of the last two rounds and remains ahead after round two.
#guard margin openOnce openOnce fixed == -14

-- After two stock draws the players can recycle two piles indefinitely.
def recycle : Plan := fun i =>
  ⟨0,false,if i.ply.val < 2 then none else some (if color (i.hand 0) == 0 then 1 else 0)⟩
def capped := play recycle recycle 0 (fun _ _ => none) 400 start
#guard capped.stock.length == 42 && (capped.past false 0 399).isSome
end Checks

#print axioms LostCities.Absolute.terminal_iff
#print axioms LostCities.Absolute.reply_gap
#print axioms LostCities.Absolute.excluded
#print axioms LostCities.Absolute.Example.seven
#print axioms LostCities.Absolute.Example.eight
#print axioms LostCities.Absolute.Example.only_ten
#print axioms LostCities.First.no_first
#print axioms LostCities.First.sixteen
#print axioms LostCities.First.reversal
#print axioms LostCities.First.Clock.witness
#print axioms LostCities.First.Clock.stock_range
