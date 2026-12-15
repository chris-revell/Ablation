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
using InvertedIndices

include(projectdir("notebooks", "forDisplacementPaper", "setupScript.jl"))

ablatedCellIndex = sortperm(radiiSystemCOM_ablated)[3]

ablatedCell = ablatedCells[ablatedCellIndex]
inFile = datadir("displacementFields", dateString, "$(dateString)_Ablated$(ablatedCell).jld2")
importedData = load(inFile)
importedDataAblated = load(datadir("displacementFields", dateString, "$(dateString)_Ablated$(ablatedCell).jld2");
                typemap=Dict("VertexModel.../VertexModelContainers.jl.VertexModelContainers.MatricesContainer" => MatricesContainer, 
                            "VertexModel.../VertexModelContainers.jl.VertexModelContainers.ParametersContainer" => ParametersContainer
                )
            )
@unpack Rablated, Aablated, Bablated, Fablated, ablationCOM = importedDataAblated

# Axis of ablated cell 
eigenVals, eigenVecs = eigen(matrices.cellShapeTensor[ablatedCell]) 
ablatedShortAxis = normalize(eigenVecs[:,1])
ablatedLongAxis = ϵᵢ*ablatedShortAxis

I = size(Bablated,1) # Number of cells after ablation 
J = size(Bablated,2) # Number of edges after ablation 
K = size(Aablated,2) # Number of vertices after ablation 
iⁱ = 1 .-findPeripheralCells(Bablated) # Internal cells
jᵖ = findPeripheralEdges(Bablated) # Peripheral edges 
jⁱ = 1 .- jᵖ    # Internal edges 
𝐜ⱼ1 = findEdgeMidpoints(R, matrices.A) 
𝐜ⱼ2 = findEdgeMidpoints(Rablated, Aablated)

xs = collect(-0.5:0.1:3.0)

cellCentresPreAblation = findCellCentresOfMass(R, matrices.A, matrices.B)
cellCentresAblated = findCellCentresOfMass(Rablated, Aablated, Bablated)

Lprimal = edgeLaplacianPrimal(Rablated, Aablated, Bablated)
Ldual = edgeLaplacianDual(Rablated, Aablated, Bablated)
μLprimal = [col for col in  eachcol((eigen(Matrix(Lprimal))).vectors)]
λLprimal = (eigen(Matrix(Lprimal))).values
μLdual = [col for col in  eachcol((eigen(Matrix(Ldual))).vectors)]
λLdual = (eigen(Matrix(Ldual))).values
cellPolygons = findCellPolygons(Rablated, Aablated, Bablated)
𝐞Parallel = findEdgeTangents(Rablated, Aablated)./(findEdgeLengths(Rablated, Aablated).^2)
𝐞Perp = [ϵᵢ*v for v in 𝐞Parallel]
# 𝐄Parallel = findCellLinks(Rablated, Aablated, Bablated)./(findCellLinkLengths(Rablated, Aablated, Bablated).^2)
# 𝐄Perp = [ϵₖ*v for v in 𝐄Parallel]
(zpar, zperp) = (1,0)
# Primal network 
harmonicFieldEdges = μLprimal[1].*(zpar.*𝐞Parallel .+ zperp.*𝐞Perp)
χⱼ = norm.(harmonicFieldEdges)
χⱼLims = (-2.0, log10(maximum(χⱼ)))
# Dual network 
# harmonicFieldLinks = μLdual[1].*(zpar.*𝐄Parallel .+ zperp.*𝐄Perp)

# Note radial vectors taken at pre-ablation position 
radialVectorsToEdges = [𝐜ⱼ1[j].-ablationCOM for j=1:size(matrices.B,2)]
radialVectorsToCells = [cellCentresPreAblation[i].-ablationCOM for i=1:size(matrices.B,1)][Not(ablatedCell)]
edgeRadii = norm.(radialVectorsToEdges)
cellRadii = norm.(radialVectorsToCells)
cellθs = atan.(getindex.(radialVectorsToCells, 1), getindex.(radialVectorsToCells, 2))
cellθorder = sortperm(cellθs)

# cellPolygons0 = findCellPolygons(R, matrices.A, matrices.B)
cellPolygonsAblated = findCellPolygons(Rablated, Aablated, Bablated)
edgeQuadrilateralsAblated = findEdgeQuadrilaterals(Rablated, Aablated, Bablated)


𝐃c𝐯 = Gradᶜ(Rablated, Aablated, Bablated, harmonicFieldEdges)
cellEdgeCounts = Vector(sum(abs.(Bablated), dims=2)[:])
contractedHarmonicField = [harmonicFieldEdges[j]⋅ablatedShortAxis for j=1:J]
cellCoarseGrained = (abs.(Bablated)*contractedHarmonicField)./cellEdgeCounts
cellCoarseGrainedLims = (-maximum(abs.(cellCoarseGrained)), maximum(abs.(cellCoarseGrained)))
logAbsCellCoarseGrained = log.(abs.(cellCoarseGrained))
signLogAbsCellCoarseGrained = sign.(cellCoarseGrained).*logAbsCellCoarseGrained
signLogAbsCellCoarseGrainedLims = (-maximum(abs.(signLogAbsCellCoarseGrained)), maximum(abs.(signLogAbsCellCoarseGrained)))


contractedDerivative = [transpose(ablatedShortAxis)*𝐃c𝐯[i]*(ablatedLongAxis) for i=1:I]
contractedDerivativeLims = (-maximum(abs.(contractedDerivative)), maximum(abs.(contractedDerivative)))
logAbsContractedDerivative = log.(abs.(contractedDerivative))
signLogAbsContractedDerivative = sign.(contractedDerivative).*log.(abs.(contractedDerivative))
signLogAbsContractedDerivativeLims = (-maximum(abs.(signLogAbsContractedDerivative)), maximum(abs.(signLogAbsContractedDerivative)))


cellCentresAblated = findCellCentresOfMass(Rablated, Aablated, Bablated)
Δrᵢ = cellCentresAblated.-cellCentres[Not(ablatedCell)]
# directionsAblated = normalize.(Δrᵢ).⋅normalize.(radialVectorsToCells)
# directionsAblated = Δrᵢ.⋅normalize.(radialVectorsToCells)
radialMovement = Δrᵢ.⋅normalize.(radialVectorsToCells)
radialMovementLims = (-maximum(abs.(radialMovement)), maximum(abs.(radialMovement)))
logAbsRadialMovement = log.(abs.(radialMovement))
signLogAbsRadialMovement = sign.(radialMovement).*logAbsRadialMovement
signLogAbsRadialMovementLims = (-maximum(abs.(signLogAbsRadialMovement)), maximum(abs.(radialMovement)))


#%%

fig = Figure(size=(2000,2000), fontsize=36)
axes = Axis[]

#####

# ROW 1

push!(axes, Axis(fig[1,1], aspect=DataAspect()))
for i=1:I
    poly!(axes[end], cellPolygonsAblated[i], color=(:black,0.0), strokecolor=(:black, 0.1), strokewidth=1)
end
arrows2d!(axes[end], 
    Point{2,Float64}.(𝐜ⱼ2), 
    Vec{2,Float64}.(harmonicFieldEdges),
    color=:red,
    lengthscale=10.0,
    )
arrows2d!(axes[end], 
    Point{2,Float64}((-15.0,-15.0)), 
    Vec{2,Float64}(ablatedShortAxis),
    color=:blue,
    lengthscale=5.0,
    )
text!(axes[end],
    Point{2,Float64}((-15.0,-18.0)), 
    text = L"̅\mathbf{\hat{m}}",
    color=:blue,
)
# Label(fig[1,1,Bottom()], L"\breve{x}_j")
Label(fig[1,1,Bottom()], L"\mathbf\breve{x}_j")

push!(axes, Axis(fig[1,2], aspect=DataAspect()))
for i=1:I
    poly!(axes[end], cellPolygonsAblated[i], color=cellCoarseGrained[i], colorrange=cellCoarseGrainedLims, colormap=:inferno, strokecolor=(:black, 0.1), strokewidth=1)
end
Label(fig[1,2,Bottom()], L"\sum_j B_{i,j} \mathbf{\breve{x}}_j\cdot \mathbf{\hat{m}} / Z_i")

push!(axes, Axis(fig[1,3], aspect=DataAspect()))
clims = (-maximum(contractedDerivative), maximum(contractedDerivative))
for i=1:I
    poly!(axes[end], cellPolygonsAblated[i], color=contractedDerivative[i], colorrange=contractedDerivativeLims, colormap=:inferno, strokecolor=(:black, 0.1), strokewidth=1)
end
Label(fig[1,3,Bottom()], L"\mathbf{\hat{m}}^T Grad^c\breve{x}_j \epsilon_i\mathbf{\hat{m}}")

push!(axes, Axis(fig[1,4], aspect=DataAspect()))
for i=1:I
    poly!(axes[end], cellPolygonsAblated[i], color=radialMovement[i], colorrange=radialMovementLims, colormap=:managua,  strokecolor=(:black,0.1), strokewidth=1)
end
Label(fig[1,4,Bottom()], L"\Delta \mathbf{r}_i \cdot \mathbf{\phi}_i")

hidedecorations!.(axes[1:4])
hidespines!.(axes[1:4])

# ROW 2

push!(axes, Axis(fig[2,1], aspect=DataAspect()))
for j=1:J
    poly!(axes[end], edgeQuadrilateralsAblated[j], color=log10(χⱼ[j]), strokecolor=(:white, 0.0), strokewidth=0, colormap=Reverse(:devon), colorrange=χⱼLims)
end
for i=1:I
    poly!(axes[end], cellPolygonsAblated[i], color=(:black,0.1), strokecolor=(:black, 0.5), strokewidth=1)
end
# Label(fig[2,1,Bottom()], L"log(|\breve{x}_j|)")
Label(fig[2,1,Bottom()], L"\log\left( |\mathbf\breve{x}_j \right)|")

push!(axes, Axis(fig[2,2], aspect=DataAspect()))
for i=1:I
    poly!(axes[end], cellPolygonsAblated[i], color=signLogAbsCellCoarseGrained[i], colorrange=signLogAbsCellCoarseGrainedLims, colormap=:inferno, strokecolor=(:black, 0.1), strokewidth=1)
end
Label(fig[2,2,Bottom()], L"\log\left( \sum_j B_{i,j} \mathbf{\breve{x}}_j\cdot \mathbf{\hat{m}} / Z_i \right)")

push!(axes, Axis(fig[2,3], aspect=DataAspect()))
clims = (-maximum(contractedDerivative), maximum(contractedDerivative))
for i=1:I
    poly!(axes[end], cellPolygonsAblated[i], color=signLogAbsContractedDerivative[i], colorrange=signLogAbsContractedDerivativeLims, colormap=:inferno, strokecolor=(:black, 0.1), strokewidth=1)
end
Label(fig[2,3,Bottom()], L"\log\left( \mathbf{\hat{m}}^T Grad^c\breve{x}_j \epsilon_i\mathbf{\hat{m}} \right)")

push!(axes, Axis(fig[2,4], aspect=DataAspect()))
# Monolayer visualisation
for i=1:I
    # if i∈centralcells
        # poly!(ax4a, cellPolygonsAblated[i], color=radialMovement[i], colormap=:managua, colorrange=(-1.0,1.0), strokewidth=1, strokecolor=(:black,0.1))
        poly!(axes[end], cellPolygonsAblated[i], color=signLogAbsRadialMovement[i], colorrange=signLogAbsRadialMovementLims, colormap=:managua, strokecolor=(:black,0.1), strokewidth=1)
    # else
        # poly!(axes[end], cellPolygonsAblated[i], color=(:black,0.1), strokewidth=1, strokecolor=(:black,0.1))
    # end
end
Label(fig[2,4,Bottom()], L"\log\left( \Delta \mathbf{r}_i \cdot \mathbf{\phi}_i \right)")

hidedecorations!.(axes[5:8])
hidespines!.(axes[5:8])

# ROW 3

push!(axes, Axis(fig[3,1]))
scatter!(axes[end], 
    log.(norm.(radialVectorsToEdges)), 
    log.(χⱼ), 
    color=(:blue, 0.2),
)
lines!(axes[end], xs, -1.0.*xs.-1.5, color=:red, linewidth=2)
lines!(axes[end], xs, -2.0.*xs.-1.5, color=:red, linewidth=2)
# lines!(axes[end], xs, -3.0.*xs.-1.5, color=:red, linewidth=2)
axes[end].xlabel = L"|\phi_i|"
axes[end].ylabel = L"\log\left(|\mathbf{\breve{x}}_j|\right)"

push!(axes, Axis(fig[3,2]))
scatter!(axes[end], log.(cellRadii), logAbsCellCoarseGrained, color=(:blue, 0.2))
lines!(axes[end], xs, -1.0.*xs.-2.3, color=:red, linewidth=2)
lines!(axes[end], xs, -2.0.*xs.-2.3, color=:red, linewidth=2)
# lines!(axes[end], xs, -3.0.*xs.-1.5, color=:red, linewidth=2)
axes[end].xlabel = L"|\phi_i|"
axes[end].ylabel = L"\log\left( \sum_j B_{i,j} \mathbf{\breve{x}}_j\cdot \mathbf{\hat{m}} / Z_i \right)"

push!(axes, Axis(fig[3,3]))
scatter!(axes[end], log.(cellRadii), logAbsContractedDerivative, color=(:blue, 0.2))
lines!(axes[end], xs, -1.0.*xs.-2.5, color=:red, linewidth=2)
lines!(axes[end], xs, -2.0.*xs.-2.5, color=:red, linewidth=2)
# lines!(axes[end], xs, -3.0.*xs.-2.5, color=:red, linewidth=2)
axes[end].xlabel = L"|\phi_i|"
axes[end].ylabel = L"\log\left( \mathbf{\hat{m}}^T Grad^c\breve{x}_j \epsilon_i\mathbf{\hat{m}} \right)"

push!(axes, Axis(fig[3,4]))
scatter!(axes[end], log.(cellRadii), logAbsRadialMovement, color=(:blue, 0.2))
lines!(axes[end], xs, -1.0.*xs.-1.5, color=:red, linewidth=2)
lines!(axes[end], xs, -2.0.*xs.-1.5, color=:red, linewidth=2)
# lines!(axes[end], xs, -3.0.*xs.-1.5, color=:red, linewidth=2)
axes[end].xlabel = L"|\phi_i|"
axes[end].ylabel = L"\log\left( \Delta \mathbf{r}_i \cdot \mathbf{\phi}_i \right)"


colsize!(fig.layout, 1, Aspect(1, 1.0))
colsize!(fig.layout, 2, Aspect(1, 1.0))
colsize!(fig.layout, 3, Aspect(1, 1.0))
colsize!(fig.layout, 4, Aspect(1, 1.0))

# rowsize!(fig.layout, 1, Relative(0.4))
# rowsize!(fig.layout, 2, Relative(0.3))
# rowsize!(fig.layout, 3, Relative(0.3))
resize_to_layout!(fig)

display(fig)


save(datadir("displacementFields", dateString, "covariantDerivative$(ablatedCell).pdf"), fig)





# ROW 4
# normalizedRadialVectorsToEdges = normalize.(radialVectorsToEdges)
# normalizedRadialVectorsToCells = normalize.(radialVectorsToCells)

# push!(axes, Axis(fig[4,1], aspect=DataAspect()))
# scatter!(axes[end], Point{2,Float64}.(norm.(harmonicFieldEdges).*normalizedRadialVectorsToEdges))
# Label(fig[4,1,Bottom()], L"|\mathbf{\breve{x}}_j|\left(\theta\right)")

# push!(axes, Axis(fig[4,2], aspect=DataAspect()))
# scatter!(axes[end], Point{2,Float64}.(cellCoarseGrained.*normalizedRadialVectorsToCells))
# Label(fig[4,2,Bottom()], L"\left( \sum_j B_{i,j} \mathbf{\breve{x}}_j\cdot \mathbf{\hat{m}} / Z_i \right)\left(\theta\right)")

# push!(axes, Axis(fig[4,3], aspect=DataAspect()))
# scatter!(axes[end], Point{2,Float64}.(contractedDerivative.*normalizedRadialVectorsToCells))
# Label(fig[4,3,Bottom()], L"\left( \mathbf{\hat{m}}^T Grad^c\breve{x}_j \epsilon_i\mathbf{\hat{m}} \right)\left(\theta\right)")

# push!(axes, Axis(fig[4,4], aspect=DataAspect()))
# scatter!(axes[end], Point{2,Float64}.(radialMovement.*normalizedRadialVectorsToCells))
# Label(fig[4,4,Bottom()], L"\left( \Delta \mathbf{r}_i \cdot \mathbf{\phi}_i \right)\left(\theta\right)")

# hidedecorations!.(axes[13:end])


# for ax = 1:3:12
#     ylims!(axes[ax], (-20.0,20.0))
#     xlims!(axes[ax], (-20.0,20.0))
# end

# for ax = 2:3:12
#     # ylims!(axes[ax], (-20.0,20.0))
#     xlims!(axes[ax], (-0.2,3.0))
# end