function u_at_X = evaluateWeightsAt(obj, weight, X, options)
    % evaluateWeightsAt(obj, weight, X)
    %
    % evaluate the weight vector at specified query points
    %
    % Input:
    %   weight      (3, obj.n_k, obj.n_k, obj.n_k) tensor of Fourier weights
    %   X           (3,P)   matrix of query coordinates
    % Output:
    %   u           (3,P)   real-valued velocity field evaluated at
    %   weights
    arguments
        obj     (1,1)       IsotropicGP
        weight  (3,:,:,:,:) double
        X       (3,:)       double
        options.Normalised (1,1) logical = false
    end
    n_trans = size(weight,5);
    P       = size(X,2);
    assert(all(size(weight,2:4) == obj.n_DFT), 'weight should be 3 x N x N x N x T, where N is the DFT size and T>=1');

    % apply normalisation if required
    if options.Normalised
        weight  = reshape(weight, [3 1 N N N n_trans]);
        weight  = pagemtimes(obj.Eij_sqrt, weight);
        weight  = squeeze(weight);
    end

    weight  = permute(weight, [2 3 4 1 5]);% N N N 3 T ordering
    u_at_X  = finuift3grid(obj.k1vec, obj.k2vec, obj.k3vec, weight(:,:,:,:), X'); % P x 3T
    u_at_X  = real(u_at_X);% ensure output is real valued
    u_at_X  = reshape(u_at_X, [P 3 n_trans]);
    u_at_X  = permute(u_at_X, [2 1 3]); % 3 x P x T
end