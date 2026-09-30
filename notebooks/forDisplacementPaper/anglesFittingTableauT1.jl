using DrWatson
using DiscreteCalculus
using CairoMakie; CairoMakie.activate!()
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
using LsqFit
@from "$(srcdir("AblateCells.jl"))" using AblateCells
@from "$(srcdir("Stresses.jl"))" using Stresses

include(projectdir("notebooks", "forDisplacementPaper", "setupScript.jl"))

nPanels = 12
fig = Figure()
axes = []
gridlayouts = []

fittingParams = []
divθs = []

# if order == "PeffRising"
#     sortedOrder = sortperm(Peffs_all[t1Edges])
# elseif order == "PeffFalling"    
#     sortedOrder = sortperm(Peffs_all[t1Edges], rev=true)
# elseif order=="Radius"     
#     sortedOrder = sortperm(radii_all[t1Edges])
# end

for t1Edge in t1Edges[1:min(nPanels, length(t1Edges))]
    
    @show t1Edge

    push!(gridlayouts, GridLayout(parent=fig))
    push!(axes, Axis(gridlayouts[end][1,1], aspect=DataAspect()))
    hidedecorations!(axes[end]); hidespines!(axes[end])
    
    importedDataT1 = load(datadir("displacementFields", dateString, "$(dateString)_T1_$(t1Edge).jld2");
                    typemap=Dict("VertexModel.../VertexModelContainers.jl.VertexModelContainers.MatricesContainer" => MatricesContainer, 
                                "VertexModel.../VertexModelContainers.jl.VertexModelContainers.ParametersContainer" => ParametersContainer
                    )
                )
    @unpack R_T1, A_T1, B_T1, F_T1, T1COM = importedDataT1

    cellCentresT1 = findCellCentresOfMass(R_T1, A_T1, B_T1)
    cellPolygonsT1 = findCellPolygons(R_T1, A_T1, B_T1)
    Δrᵢ = cellCentresT1.-cellCentres
    radiusVectorsT1 = ([cellCentres[i].-T1COM for i=1:size(B_T1,1)])
    directionsT1 = normalize.(Δrᵢ).⋅normalize.(radiusVectorsT1)
    θs = atan.(getindex.(radiusVectorsT1, 1), getindex.(radiusVectorsT1, 2))
    centralcells = [i for i in findall(x->norm(x)<centralCellThreshold*maximum(norm.(radiusVectorsT1)), radiusVectorsT1)]
    
    # Monolayer visualisation
    for i=1:size(B_T1,1)
        if i∈centralcells
            poly!(axes[end], cellPolygonsT1[i], color=directionsT1[i], colormap=:managua, colorrange=(-1.0,1.0), strokewidth=1, strokecolor=(:black,0.1))
        else
            poly!(axes[end], cellPolygonsT1[i], color=(:black,0.1), strokewidth=1, strokecolor=(:black,0.1))
        end
    end

    # Resize axis panel
    axwidth, axheight = widths(axes[end].scene.viewport[])
    axes[end].width = axwidth
    axes[end].height = axheight

    # push!(axes, Axis(gridlayouts[end][1,2]))
    # ylims!(axes[end], (-1.0,1.0))

    # # Raw data
    # θsTruncated = θs[centralcells]
    # θsSorted = sort(θsTruncated)
    # radiusVectorsSorted = radiusVectorsT1[sortperm(θsTruncated)]

    # directionsTruncated = directionsT1[centralcells]
    # directionsSorted = directionsTruncated[sortperm(θsTruncated)]
    # scatter!(axes[end], θsSorted, directionsSorted, color=:red)
    # eigenVals, eigenVecs = eigen(matrices.cellShapeTensor[t1Edge]) 
    # divθ = atan(eigenVecs[1,1], eigenVecs[2,1])
    # # p0 = [aOverb, divθ]
    # # p0 = [0.0,0.0]
    # # p0 = rand(2)
    # p0 = rand(5)
    # localFit = curve_fit(ϕ, θsSorted, directionsSorted, p0)

    # bestFitDirections = ϕ(θsSorted, localFit.param)
    # lines!(axes[end], θsSorted, bestFitDirections, linewidth=2, color=(:blue,0.75))

    # PeffString = @sprintf("%.5f", Peffs_all[t1Edge])
    # Label(gridlayouts[end][2,:], L"Cell\ %$(t1Edge),\ p_{eff}=%$PeffString", fontsize=10)

    # colsize!(gridlayouts[end], 1, Relative(0.6))
    # colsize!(gridlayouts[end], 2, Aspect(1,1.0))

    # push!(fittingParams, localFit.param)
    # push!(divθs, divθ)

end

for i=1:min(nPanels, length(t1Edges))
    fig[fld1(i,2), mod1(i,2)] = gridlayouts[i]
end

resize_to_layout!(fig)
display(fig)
dateStringOut = "$(Dates.format(Dates.now(),"yy-mm-dd-HH-MM-SS"))"
save(datadir("displacementFields", dateString, "tableauDirectionsT1$(dateStringOut)$(order).pdf"), fig)
