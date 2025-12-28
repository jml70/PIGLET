function setMeanFlow(obj, U_mean)
    % setMeanFlow(U_mean)
    % given the mean flow U_mean defined on a grid matching
    % the internal grid of the HomogeneousGP object, set the
    % meanWeights property to represent this mean flow.
    % 
    % Input:
    %   obj         (1,1)   HomogeneousGP object
    %   U_mean      (:,:,:,3) mean velocity field on grid points

    arguments
        obj     (1,1) HomogeneousGP
        U_mean  (:,:,:,3) double % mean velocity field on grid points
    end
    %% check size
    assert(isequal(size(U_mean), [obj.n_x 3]), 'U_mean must be of size (n_x(1), n_x(2), n_x(3), 3)')

    %% Fourier transform to get weights
    U_four      = fft(fft(fft(U_mean,[],3),[],2),[],1); % (n1,n2,n3,3)
    obj.meanWeights = permute(U_four, [4 5 1 2 3]); % (3,1,n1,n2,n3)
end