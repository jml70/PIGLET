function weights = unNormaliseWeights(obj, normweights)
    % undo normalisation of weights 
    % 
    % Input:
    %   obj         (1,1)   ChannelGP object
    %   normweights (N,1)   real-valued and normalised weight vector
    % Output:
    %   weights     (n_spline,3,n_k2,n_k3) weights suitable for evaluation
    %               using evaluateWeightsAt
    arguments
        obj         (1,1)       ChannelGP
        normweights (:,:,:,:)   double
    end

    n_spline        = obj.n_basis;
    n_k2            = obj.n_k2;
    n_k3            = obj.n_k3;

    % pre-compute Rij_four_sqrt if necessary
    obj.updateKernelStandardDeviation('ForceUpdate', false);

    % convert back from real valued format
    iconj2          = [1 obj.n_k2:-1:2];
    iconj3          = [1 obj.n_k3:-1:2];
    normweights     = reshape(normweights, [3*n_spline 1 n_k2 n_k3]);
    normweights     =  1/2*(normweights + normweights(:,:,iconj2,iconj3)) ...
                    + 1i/2*(normweights - normweights(:,:,iconj2,iconj3));
    % account for normalisation
    weights         = pagemtimes(obj.kernelFactor, normweights);
    % reshape
    weights         = reshape(weights, [n_spline 3 n_k2 n_k3]);