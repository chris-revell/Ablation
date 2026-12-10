using DrWatson
using DiscreteCalculus
using CairoMakie
using StaticArrays
using VertexModel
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
using CircularArrays
using StatsBase
# using LsqFit
using NonlinearSolve
using DataFrames
using CSV
@from "$(srcdir("AblateCells.jl"))" using AblateCells
@from "$(srcdir("Stresses.jl"))" using Stresses

CairoMakie.activate!()

include(projectdir("notebooks", "forDisplacementPaper", "setupScript.jl"))

is = Int64[]
as = Float64[]
bs = Float64[]
cs = Float64[]
ds = Float64[]
es = Float64[]
divθs = Float64[]
rs = Float64[]
Δs = Float64[]

for ablatedCell in ablatedCells

    @show ablatedCell

    importedDataAblated = load(datadir("displacementFields", dateString, "$(dateString)_Ablated$(ablatedCell).jld2");
                    typemap=Dict("VertexModel.../VertexModelContainers.jl.VertexModelContainers.MatricesContainer" => MatricesContainer, 
                                "VertexModel.../VertexModelContainers.jl.VertexModelContainers.ParametersContainer" => ParametersContainer
                    )
                )          
    @unpack Rablated, Aablated, Bablated, Fablated, ablationCOM = importedDataAblated
    cellCentresAblated = findCellCentresOfMass(Rablated, Aablated, Bablated)
    cellPolygonsAblated = findCellPolygons(Rablated, Aablated, Bablated)
    Δrᵢ = cellCentresAblated.-cellCentres[Not(ablatedCell)]
    radiusVectors = ([cellCentres[i].-ablationCOM for i=1:size(matrices.B,1)])[Not(ablatedCell)]
    radii = norm.(radiusVectors)
    radialDisplacements = Δrᵢ.⋅normalize.(radiusVectors)
    θs = atan.(getindex.(radiusVectors, 1), getindex.(radiusVectors, 2))
    θsSorted = sort(θs)
    radiusVectorsSorted = radiusVectors[sortperm(θs)]
    # Raw data
    radialDisplacementsSorted = radialDisplacements[sortperm(θs)]
    eigenVals, eigenVecs = eigen(matrices.cellShapeTensor[ablatedCell]) 
    divθ = atan(eigenVecs[1,1], eigenVecs[2,1])

    lowerbounds = [-Inf, -Inf, -π/2, -1.5, -1.5]
    upperbounds = [Inf, Inf, π/2, 0.5, 0.5]
    u0 = [1.0, 1.0, 0.0, -1.0, -1.0]
    p = hcat(θs, radii, radialDisplacements)
    nlls_prob = NonlinearLeastSquaresProblem(lossFunctionReduced2, u0, p; ub=upperbounds, lb=lowerbounds)
    sol = solve(
        nlls_prob, 
        LevenbergMarquardt(); #GaussNewton()
        maxiters = 1000, #show_trace = Val(true),
        trace_level = TraceWithJacobianConditionNumber(25),
    )

    exportParams = copy(sol.u)
    if exportParams[2]<0
        exportParams[2] = -exportParams[2]
        exportParams[3] = exportParams[3]-sign(exportParams[3])*π
    end
    
    iᵖinds = findall(x->x!=0, findPeripheralCells(matrices.B))
    rs_local = norm.([R[i] .- ablationCOM for i in iᵖinds])
    distanceToPeriphery = findmin(rs_local)[2]

    dummyθs = collect(-π:0.01:π)
    bestFitDisplacements = ϕReduced2(θsSorted, norm.(radiusVectorsSorted), exportParams)
    Δslocal = (radialDisplacementsSorted.-bestFitDisplacements).^2

    push!(is, ablatedCell)
    push!(as, exportParams[1])
    push!(bs, exportParams[2])
    push!(cs, exportParams[3])
    push!(ds, exportParams[4])
    push!(es, exportParams[5])
    push!(divθs, divθ)
    push!(rs, distanceToPeriphery)
    push!(Δs, sum(Δslocal)/length(θsSorted))

end

df = DataFrame(i=is,
    a = as, 
    b = bs, 
    c = cs, 
    d = ds, 
    e = es, 
    divθ = divθs,
    r = rs,
    ζᵢ = ζᵢ[is],
    Peff = Peffs_all[is],
    Aᵢ = matrices.cellAreas[is],
    Lᵢ = matrices.cellPerimeters[is],
    Δ = Δs,
)

# jldsave(datadir("displacementFields", dateString, "fittingParamsAblation.jld2"); df)
CSV.write(datadir("displacementFields", dateString, "fittingParamsAblationReduced2.csv"), df)
println("Saved at $(datadir("displacementFields", dateString, "fittingParamsAblationReduced2.csv"))")
println("Done")