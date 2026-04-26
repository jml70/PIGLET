function vgt = vgt(obj, weights, query)
    % evaluate velocity gradient tensor at query points from process weights
    % Input:
    %   weights     (3,1,n1,n2,n3) double
    %               process weights for each Fourier mode
    %   query       (3,Q) double
    %               spatial coordinates of Q query points
    % Output:
    %   vgt         (3,3,Q) double
    %               velocity gradient tensor at query points, 
    %               vgt(i,j,q) = du_i/dx_j at query point q
    
    arguments
        obj         (1,1)       HomogeneousGP
        weights    
        query       (3,:)       double {mustBeReal}
    end
    Q           = size(query,2); % number of query points
    T           = size(weights,2); % number of realisations
    
    if size(weights,3) == 1
        % if weights are given as real-valued fields, convert to Fourier coefficients
        weights    = obj.toTensorWeights(weights, 'Normalised', false);
    end
    assert(isequal(size(weights), [3, T, obj.n_x]), ...
        'size of weights should be (3,%d,%d,%d,%d)', T, obj.n_x(1), obj.n_x(2), obj.n_x(3));
    
    %% compute velocity gradient in physical space
    Dx          = cell(1,3);
    Dx{1}       = reshape(1i*obj.k1vec, [1,1,obj.n_x(1),1,1]); % 1,1,n1,1,1
    Dx{2}       = reshape(1i*obj.k2vec, [1,1,1,obj.n_x(2),1]); % 1,1,1,n2,1
    Dx{3}       = reshape(1i*obj.k3vec, [1,1,1,1,obj.n_x(3)]); % 1,1,1,1,n3
    % zero component at Nyquist frequency if even
    % if mod(obj.n_x(1),2) == 0
    %     Dx{1}(obj.n_x(1)/2+1) = 0;
    % end
    % if mod(obj.n_x(2),2) == 0
    %     Dx{2}(obj.n_x(2)/2+1) = 0;
    % end
    % if mod(obj.n_x(3),2) == 0
    %     Dx{3}(obj.n_x(3)/2+1) = 0;
    % end

    %% evaluate velocity gradient using designMatrixProduct
    vgt             = zeros(3,3,Q); % preallocate output
    for j = 1 : 3
        % differentiate in Fourier space
        weights_dx      = weights .* Dx{j}; % (3,T,n1,n2,n3)
        % enforce conjugate symmetry
        ik1p            = [1 obj.n_x(1):-1:2];
        ik2p            = [1 obj.n_x(2):-1:2];
        ik3p            = [1 obj.n_x(3):-1:2];
        weights_dx  = 0.5*(weights_dx + conj(weights_dx(:,:,ik1p,ik2p,ik3p)));
        % compute VGT
        vgt(:,j,:)      = reshape(obj.designMatrixProduct(weights_dx, query), [3 1 Q]); % (3,1,Q)
    end