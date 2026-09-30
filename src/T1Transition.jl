#
#  T1Transition.jl
#  Ablation 
#
#

module T1Transition

# Julia packages
using DiscreteCalculus
using SparseArrays

# Local modules
# @from "$(srcdir("X.jl"))" using X

function t1Transition!(R, A, B, js, ϵ)
    
    edgeTangents = findEdgeTangents(R, A)    
    jᵖ = findPeripheralEdges(B)
    C = findC(A, B)

    for j in js

        # Find vertices a and b at either end of the short edge j
        a = findall(x -> x > 0, @view A[j, :])[1]
        b = findall(x -> x < 0, @view A[j, :])[1]
        # Find cells around vertices a and b
        aCells = findall(x -> x != 0, @view C[:, a])
        bCells = findall(x -> x != 0, @view C[:, b])
        if length(aCells) <= 1 || length(bCells) <= 1 
            # Exclude edges for which one vertex belongs to only one cell
            println("This edge cannot transition")
        elseif jᵖ[j] == 0
            # Non-peripheral edge with 4 surrounding cells
            # Find cells 𝒫, 𝒬, ℛ, 𝒮 surrounding vertices a and b
            𝒬 = findall(x -> x > 0, @view B[:, j])[1] # Assume edge j has positive (clockwise) orientation with respect to cell 𝒬
            𝒮 = findall(x -> x < 0, @view B[:, j])[1] # Assume edge j has negative (anti-clockwise) orientation with respect to cell 𝒮                
            aEdges = findall(x -> x != 0, @view A[:, a])                # Find all edges around vertex a
            k = setdiff(aEdges, findall(x -> x != 0, @view B[𝒬, :]))[1]  # Find edge k around vertex a that is not shared by cell 𝒬
            bEdges = findall(x -> x != 0, @view A[:, b])                # Find all edges around vertex b
            m = setdiff(bEdges, findall(x -> x != 0, @view B[𝒮, :]))[1]  # Find edge m around vertex b that is not shared by cell 𝒮                    
            # Assume cell 𝒫 shares vertex a, which has positive orientation with respect to edge j
            𝒫 = setdiff(aCells, [𝒬, 𝒮]) # NB This is an array that may have 1 element or be empty since cell 𝒫 may not exist if vertex a is at the periphery, but the algorithm is generalised to accommodate this
            # Assume cell ℛ shares vertex b, which has negative orientation with respect to edge j
            ℛ = setdiff(bCells, [𝒬, 𝒮]) # NB This is an array that may have 1 element or be empty since cell ℛ may not exist if vertex b is at the periphery, but the algorithm is generalised to accommodate this    
            # Remove edge j from cells 𝒬 and 𝒮, assuming orientation from clockwise rotation of edge j
            B[𝒬, j] = 0
            B[𝒮, j] = 0
            # Add edge j to cells ℛ and 𝒫, assuming orientation from clockwise rotation of edge j
            B[ℛ, j] .= 1
            B[𝒫, j] .= -1 # NB using . notation here and passing ℛ and 𝒫 as an array rather than a single value accommodates the possibility that ℛ or 𝒫 is an empty array
            # Add vertex b to edge k, setting orientation from previous orientation of edge a
            A[k, b] = A[k, a]
            # Remove vertex a from edge k
            A[k, a] = 0
            # Add vertex a to edge m, setting orientation from previous orientation of edge b
            A[m, a] = A[m, b]
            # Remove vertex b from edge m 
            A[m, b] = 0
        else
            # Boundary edge 
            # Find cells 𝒫, 𝒬, ℛ surrounding vertices a and b. There is no cell 𝒮.
            𝒬 = findall(x -> x != 0, @view B[:, j])[1]
            # Assume cell 𝒫 shares vertex a, which has positive orientation with respect to edge j
            𝒫 = setdiff(aCells, [𝒬])[1]
            # Assume cell ℛ shares vertex b, which has negative orientation with respec to edge j
            ℛ = setdiff(bCells, [𝒬])[1]

            aEdges = findall(x -> x != 0, @view A[:, a])                            # Find all edges around vertex a
            k = setdiff(aEdges, findall(x -> x != 0, @view B[𝒬, :]))[1]              # Find edge k around vertex a that is not shared by cell 𝒬
            bEdges = findall(x -> x != 0, @view A[:, b])                            # Find all edges around vertex b
            m = (findall(x -> x != 0, @view B[𝒬, :])∩findall(x -> x != 0, @view B[ℛ, :]))[1]    # Find edge m around vertex b that is shared by 𝒬 and ℛ

            # Add edge j to cells ℛ and 𝒫
            B[ℛ, j] = B[𝒬, j]
            B[𝒫, j] = -B[𝒬, j]
            # Remove edge j from cell 𝒬
            B[𝒬, j] = 0
            # Add vertex b to edge k, setting orientation from previous orientation of edge a
            A[k, b] = A[k, a]
            # Remove vertex a from edge k
            A[k, a] = 0
            # Add vertex a to edge m, setting orientation from previous orientation of edge b
            A[m, a] = A[m, b]
            # Remove vertex b from edge m 
            A[m, b] = 0
        end

        R[b] = R[b] .+ 0.5.*edgeTangents[j] .+ 0.5.*ϵ*edgeTangents[j]
        R[a] = R[a] .- 0.5.*edgeTangents[j] .- 0.5.*ϵ*edgeTangents[j]

    end
    
    return R, A, B

end

export t1Transition!

end