import Layout

open SpireSemantics RouterArray RouterGrid
namespace MeshProof

set_option maxHeartbeats 0
set_option maxRecDepth 100000

theorem output_independent (s : RTL.State) (i : MeshIO.Inputs) :
    RTL.machine.out s i = ports s := by rfl

theorem observe (w : Model) : ports (encode w) = expected w := by rfl

theorem reset (X W : Matrices) : RTL.machine.init = encode (RouterArray.run R C X W 0) := by rfl

-- The Spire write buffer uses nested muxes. Check every control combination.
def latch (s : Stage) (a : CoreInterface.Outputs) (b : Interface.Outputs) : Stage :=
  { Stage.next s a b with
    full := mux s.full (mux b.c_wr_ready 0#1 1#1) a.wr_valid
    wr_addr := mux s.full s.wr_addr (mux a.wr_valid a.wr_addr s.wr_addr)
    wr_data := mux s.full s.wr_data (mux a.wr_valid a.wr_data s.wr_data) }

theorem latch_eq (s : Stage) (a : CoreInterface.Outputs) (b : Interface.Outputs) :
    latch s a b = Stage.next s a b := by
  have bit (x : BitVec 1) : x = 0#1 ∨ x = 1#1 := by revert x; decide
  unfold latch Stage.next
  rcases bit s.full with h|h <;> rcases bit a.wr_valid with v|v <;> rcases bit b.c_wr_ready with u|u <;>
    simp [mux, h, v, u]

-- Current Spire treats subtraction as signed. Both translations retain the low two bits.
def decHop (h : BitVec 2) : BitVec 2 := resizeS 2 (subUU 3 h 1#1)

theorem dec_eq (h : BitVec 2) : decHop h = resizeU 2 (subUU 3 h 1#1) := by revert h; decide

def physical (X W : Matrices) (w : Model) : Model :=
  let v := RouterArray.step R C (xmem X) (wmem W) w
  { v with
    st := fun r c => latch (w.st r c) (coreOut C w r c) (routerOut R w r c)
    g := { v.g with
      xr := fun r c => match c with
        | 0 => v.g.xr r 0
        | j+1 => { v.g.xr r (j+1) with hop := decHop (w.g.xr r j).hop }
      wr := fun r c => match r with
        | 0 => v.g.wr 0 c
        | j+1 => { v.g.wr (j+1) c with hop := decHop (w.g.wr j c).hop } } }

theorem physical_eq (X W : Matrices) (w : Model) :
    physical X W w = RouterArray.step R C (xmem X) (wmem W) w := by
  let v := RouterArray.step R C (xmem X) (wmem W) w
  have hx : (physical X W w).g.xr = v.g.xr := by
    funext r c
    cases c with
    | zero => rfl
    | succ c =>
      change { v.g.xr r (c+1) with hop := decHop (w.g.xr r c).hop } = _
      rw [dec_eq]
      rfl
  have hw : (physical X W w).g.wr = v.g.wr := by
    funext r c
    cases r with
    | zero => rfl
    | succ r =>
      change { v.g.wr (r+1) c with hop := decHop (w.g.wr r c).hop } = _
      rw [dec_eq]
      rfl
  have hs : (physical X W w).st = v.st :=
    funext fun r => funext fun c => latch_eq (w.st r c) (coreOut C w r c) (routerOut R w r c)
  change { v with st := (physical X W w).st,
                  g := { v.g with xr := (physical X W w).g.xr, wr := (physical X W w).g.wr } } = v
  rw [hx, hw, hs]

theorem routers (X W : Matrices) (w : Model) :
    (advance X W (encode w)).child0 = (encode (physical X W w)).child0 := by
  funext r c
  match r with
  | 0 | 1 | 2 | 3 =>
    match c with
    | 0 | 1 | 2 | 3 => rfl

theorem cores (X W : Matrices) (w : Model) :
    (advance X W (encode w)).child1 = (encode (physical X W w)).child1 := by
  funext r c
  match r with
  | 0 | 1 | 2 | 3 =>
    match c with
    | 0 | 1 | 2 | 3 => rfl

theorem advance_encode (X W : Matrices) (w : Model) :
    advance X W (encode w) = encode (RouterArray.step R C (xmem X) (wmem W) w) := by
  rw [← physical_eq]
  let s := advance X W (encode w)
  let t := encode (physical X W w)
  have h : s = { t with child0 := s.child0, child1 := s.child1 } := by rfl
  exact h.trans (by rw [show s.child0 = t.child0 from routers X W w, show s.child1 = t.child1 from cores X W w])

end MeshProof
