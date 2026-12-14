using DrWatson
using DiscreteCalculus
using CairoMakie; CairoMakie.activate!()
using StaticArrays
using LinearAlgebra
using SparseArrays
using Random
using Colors 
using JLD2
using Dates
using FromFile
using InvertedIndices
using LaTeXStrings
using Printf
using NonlinearSolve

@from "$(srcdir("AblateCells.jl"))" using AblateCells
@from "$(srcdir("Stresses.jl"))" using Stresses

include(projectdir("notebooks", "forDisplacementPaper", "setupScript.jl"))  

ablatedCellIndex = sortperm(radii_ablated)[3]

ablatedCell = ablatedCells[ablatedCellIndex]
inFile = datadir("displacementFields", dateString, "$(dateString)_Ablated$(ablatedCell).jld2")
importedData = load(inFile)
importedDataAblated = load(datadir("displacementFields", dateString, "$(dateString)_Ablated$(ablatedCell).jld2");
                typemap=Dict("VertexModel.../VertexModelContainers.jl.VertexModelContainers.MatricesContainer" => MatricesContainer, 
                            "VertexModel.../VertexModelContainers.jl.VertexModelContainers.ParametersContainer" => ParametersContainer
                )
            )
@unpack Rablated, Aablated, Bablated, Fablated, ablationCOM = importedDataAblated

I = size(Bablated,1) # Number of cells after ablation 
J = size(Bablated,2) # Number of edges after ablation 
K = size(Aablated,2) # Number of vertices after ablation 
iⁱ = 1 .-findPeripheralCells(Bablated) # Internal cells
jᵖ = findPeripheralEdges(Bablated) # Peripheral edges 
jⁱ = 1 .- jᵖ    # Internal edges 
𝐜ⱼ2 = findEdgeMidpoints(Rablated, Aablated)

Lprimal = edgeLaplacianPrimal(Rablated, Aablated, Bablated)
μLprimal = [col for col in  eachcol((eigen(Matrix(Lprimal))).vectors)]
λLprimal = (eigen(Matrix(Lprimal))).values
𝐞Parallel = findEdgeTangents(Rablated, Aablated)./(findEdgeLengths(Rablated, Aablated).^2)
𝐞Perp = [ϵᵢ*v for v in 𝐞Parallel]
(zpar, zperp) = (1,0)
harmonicFieldEdges = μLprimal[1].*(zpar.*𝐞Parallel .+ zperp.*𝐞Perp)


cellPolygonsAblated = findCellPolygons(Rablated, Aablated, Bablated)

#%%

# field = 𝐜ⱼ2
# field = [normalize(c.-ablationCOM) for c in 𝐜ⱼ2]
field = harmonicFieldEdges

𝐃c𝐯 = Gradᶜ(Rablated, Aablated, Bablated, field)

contractedDerivative = [transpose([1,0])*𝐃c𝐯[i]*([0,1]) for i=1:I]
contractedDerivativeLims = symmetricLimits(contractedDerivative)
# contractedDerivativeLims = (-0.0000000001, 0.0000000001)
logAbsContractedDerivative = log.(abs.(contractedDerivative))
signLogAbsContractedDerivative = sign.(contractedDerivative).*log.(abs.(contractedDerivative))
signLogAbsContractedDerivativeLims = symmetricLimits(signLogAbsContractedDerivative)

fig = Figure(size=(1000,1000), fontsize=12)
ax = Axis(fig[1,1])
for i=1:I
    poly!(ax, cellPolygonsAblated[i], color=signLogAbsContractedDerivative[i], colorrange=signLogAbsContractedDerivativeLims, colormap=:bam, strokecolor=(:black, 0.1), strokewidth=1)
end
display(fig)
save("plot3.png", fig)

#%%
field = 𝐜ⱼ2
𝐃c𝐯 = Gradᶜ(Rablated, Aablated, Bablated, field)
diagonals = []
for x in 𝐃c𝐯
    append!(diagonals, diag(x).-[1.0,1.0])
end
@show maximum(diagonals)

#%%
function rVal(rs, p)
    out = []
    for r in rs
        tmp = p[1] + p[3]*r^p[2]
        push!(out, tmp)
    end
    return out
end
lossFunctionLocal(u, p) = rVal(p[:,1], u).-p[:,2]

field = [normalize(c.-ablationCOM) for c in 𝐜ⱼ2]
𝐃c𝐯 = Gradᶜ(Rablated, Aablated, Bablated, field)
contractedDerivative = [transpose([1,0])*𝐃c𝐯[i]*([0,1]) for i=1:I]
p = hcat(radii_all[Not(ablatedCell)], abs.(contractedDerivative))
nlls_prob = NonlinearLeastSquaresProblem(lossFunctionLocal, [1.0,1.0,-1.0], p)#; ub=upperbounds, lb=lowerbounds)
sol = solve(
    nlls_prob, 
    LevenbergMarquardt(); #GaussNewton()
    maxiters = 1000, #show_trace = Val(true),
    trace_level = TraceWithJacobianConditionNumber(25),
)

fig = Figure()
ax = Axis(fig[1,1])
scatter!(ax, log.(radii_all[Not(ablatedCell)]), log.(abs.(contractedDerivative)), color=(:blue, 0.1))
display(fig)

