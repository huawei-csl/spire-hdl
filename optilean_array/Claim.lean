import Kernel
import ArrayCompose

/- The statement depends on the generated machine and the published memory and
   matrix semantics. No proposed state mapping or implementation proof is imported. -/
open RouterArray
namespace MeshProof

abbrev Matrices := Nat → Nat → AccelTask.Mat

def readPorts (X W : Matrices) (o : MeshIO.Outputs) : MeshIO.Inputs :=
  { xr_data_0 := xmem X 0 o.xq_hop_0.toNat o.xq_addr_0.toNat,
    wr_data_0 := wmem W o.wq_hop_0.toNat 0 o.wq_addr_0.toNat,
    xr_data_1 := xmem X 1 o.xq_hop_1.toNat o.xq_addr_1.toNat,
    wr_data_1 := wmem W o.wq_hop_1.toNat 1 o.wq_addr_1.toNat,
    xr_data_2 := xmem X 2 o.xq_hop_2.toNat o.xq_addr_2.toNat,
    wr_data_2 := wmem W o.wq_hop_2.toNat 2 o.wq_addr_2.toNat,
    xr_data_3 := xmem X 3 o.xq_hop_3.toNat o.xq_addr_3.toNat,
    wr_data_3 := wmem W o.wq_hop_3.toNat 3 o.wq_addr_3.toNat }

def yPort (o : MeshIO.Outputs) (r : Fin 4) : RouterGrid.Flit (BitVec 4 × BitVec 44) :=
  match r with
  | 0 => ⟨o.yw_valid_0, o.yw_hop_0, o.yw_addr_0, o.yw_data_0⟩
  | 1 => ⟨o.yw_valid_1, o.yw_hop_1, o.yw_addr_1, o.yw_data_1⟩
  | 2 => ⟨o.yw_valid_2, o.yw_hop_2, o.yw_addr_2, o.yw_data_2⟩
  | 3 => ⟨o.yw_valid_3, o.yw_hop_3, o.yw_addr_3, o.yw_data_3⟩

def done (o : MeshIO.Outputs) (r c : Fin 4) : BitVec 1 :=
  match r with
  | 0 => (match c with | 0 => o.done_0_0 | 1 => o.done_0_1 | 2 => o.done_0_2 | 3 => o.done_0_3)
  | 1 => (match c with | 0 => o.done_1_0 | 1 => o.done_1_1 | 2 => o.done_1_2 | 3 => o.done_1_3)
  | 2 => (match c with | 0 => o.done_2_0 | 1 => o.done_2_1 | 2 => o.done_2_2 | 3 => o.done_2_3)
  | 3 => (match c with | 0 => o.done_3_0 | 1 => o.done_3_1 | 2 => o.done_3_2 | 3 => o.done_3_3)

-- Read requests and Y writes come entirely from registered outputs. Feedback
-- through the external memory is acyclic. The zero argument is immaterial.
def ports (s : RTL.State) : MeshIO.Outputs :=
  RTL.machine.out s ⟨0,0,0,0,0,0,0,0⟩

def advance (X W : Matrices) (s : RTL.State) : RTL.State := RTL.machine.next s (readPorts X W (ports s))

-- Closed execution of the actual generated machine. Only the external memory
-- observes the registered edge ports. Its log is the OptiLean Y port history.
def states (X W : Matrices) : Nat → RTL.State
  | 0 => RTL.machine.init
  | t + 1 => advance X W (states X W t)

def delivered (X W : Matrices) (r c : Fin 4) : Nat → List (Nat × BitVec 44)
  | 0 => []
  | t + 1 =>
    let y := yPort (ports (states X W t)) r
    delivered X W r c t ++
      (if y.valid = 1#1 ∧ y.hop.toNat + c.val = 3 then [(y.pay.1.toNat, y.pay.2)] else [])

def finished (X W : Matrices) (r c : Fin 4) (t : Nat) : Prop :=
  done (ports (states X W t)) r c = 1#1

def result (X W : Matrices) (r c : Fin 4) (t : Nat) : Prop :=
  ∀ a, a < 16 → ymem (delivered X W r c t) a = some (AccelTask.yWord (X r c) (W r c) a)

/-- Bounds are measured from the initial state, before the first rising edge. -/
def Claim : Prop :=
  (∀ (s : RTL.State) (i : MeshIO.Inputs), RTL.machine.out s i = ports s) ∧
  ∀ (X W : Matrices) (r c : Fin 4),
    (∃ t, t ≤ 888 ∧ finished X W r c t ∧ (∀ u, u < t → ¬ finished X W r c u) ∧
       (∀ u, t ≤ u → finished X W r c u) ∧ (∀ u, t + 28 ≤ u → result X W r c u)) ∧
    (finished X W r c 888 ∧ ∀ u, 916 ≤ u → result X W r c u)

end MeshProof
